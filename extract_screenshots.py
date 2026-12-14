"""OCR the MP Tenders screenshots and build an auditable raw dataset."""
import argparse
import csv
import re
import zipfile
from datetime import datetime
from pathlib import Path

from rapidocr_onnxruntime import RapidOCR


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "data" / "raw_screenshots" / "year wise data"
OCR_DIR = ROOT / "data" / "ocr_text"
RAW_CSV = ROOT / "data" / "raw_tenders.csv"


def ocr_text(engine: RapidOCR, image: Path) -> str:
    result, _ = engine(str(image))
    if not result:
        return ""
    return "\n".join(item[1] for item in result)


def clean_value(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" :|-")


def normalize_id(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def first_match(pattern: str, text: str, flags: int = 0) -> str:
    match = re.search(pattern, text, flags=flags)
    return clean_value(match.group(1)) if match else ""


def labeled_value(text: str, label: str, stop_labels: tuple[str, ...] = ()) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    label_pattern = re.escape(label).replace(r"\ ", r"\s*")
    pattern = re.compile(rf"{label_pattern}\s*[:\-]?\s*(.*)", re.IGNORECASE)
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if not match:
            continue
        value = clean_value(match.group(1))
        if value:
            return value
        values = []
        for next_line in lines[index + 1 :]:
            if any(
                re.match(rf"{re.escape(stop)}\s*[:\-]?", next_line, re.IGNORECASE)
                for stop in stop_labels
            ):
                break
            values.append(next_line)
        return clean_value(" ".join(values))
    return ""


def parse_screenshot(text: str, source_file: str, category: str, year: int) -> dict:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = "\n".join(lines)

    tender_id_match = re.search(r"[0-9]{4}_[A-Z0-9_]+", joined, re.IGNORECASE)
    tender_id = tender_id_match.group(0) if tender_id_match else ""
    reference = labeled_value(
        joined,
        "Tender Reference Number",
        ("Tender Title", "Cover System"),
    )
    title = labeled_value(joined, "Tender Title", ("Cover System",))
    organization = labeled_value(
        joined,
        "Organisation Chain",
        ("Tender ID", "Tender Reference Number"),
    )
    if not organization:
        organization = labeled_value(
            joined,
            "Organization Chain",
            ("Tender ID", "Tender Reference Number"),
        )
    contract_date = first_match(
        r"Contract\s*Date\s*\n\s*(\d{2}-[A-Za-z]{3}-\d{4})",
        joined,
        re.IGNORECASE,
    )
    total_contract_value = first_match(
        r"Total\s*Contract\s*Value\s*\n\s*(?:INR\s*)?([0-9][0-9,]*)",
        joined,
        re.IGNORECASE,
    )
    awarded_section = first_match(
        r"Awarded\s*Value\s*\n([\s\S]*?)(?:Congratulations|$)",
        joined,
        re.IGNORECASE,
    )
    awarded_value = ""
    award_match = re.search(
        r"INR\s*\n?\s*([0-9][0-9,]*)",
        awarded_section,
        flags=re.IGNORECASE,
    )
    if award_match:
        awarded_value = award_match.group(1)

    return {
        "source_file": source_file,
        "year": year,
        "category": category,
        "tender_id": tender_id,
        "tender_reference_number": reference,
        "tender_title": title,
        "organization_chain": organization,
        "contract_date": contract_date,
        "total_contract_value": total_contract_value,
        "awarded_value": awarded_value,
        "summary_source_file": source_file,
        "ocr_text": joined,
    }


def parse_list(text: str) -> dict[str, dict[str, str]]:
    ids = list(
        re.finditer(
            r"\[?([0-9]{4}[A-Z0-9_]+)\]?",
            text,
            flags=re.IGNORECASE,
        )
    )
    rows = {}
    for index, match in enumerate(ids):
        normalized = normalize_id(match.group(1))
        if normalized in rows:
            continue
        start = ids[index - 1].end() if index else 0
        context = text[start : match.end()]
        published = re.search(
            r"(\d{2}-[A-Za-z]{3}-\d{4}\s+\d{2}:\d{2}\s*(?:AM|PM))",
            context,
            flags=re.IGNORECASE,
        )
        award = re.search(
            r"(\d{2}-[A-Za-z]{3}-\d{4})(?!\s+\d{2}:\d{2})",
            context,
            flags=re.IGNORECASE,
        )
        title_ref = re.search(
            r"\[(.*?)\]\s*\[(.*?)\]\s*/\s*\[?" + re.escape(match.group(1)) + r"\]?",
            context,
            flags=re.IGNORECASE | re.DOTALL,
        )
        after = text[match.end() : ids[index + 1].start() if index + 1 < len(ids) else None]
        organization = ""
        for line in after.splitlines():
            line = line.strip()
            if line and not re.match(r"(AOC|View|S\.No|$)", line, re.IGNORECASE):
                organization = clean_value(line)
                break
        rows[normalized] = {
            "published_date": published.group(1) if published else "",
            "award_date": award.group(1) if award else "",
            "tender_title": clean_value(title_ref.group(1)) if title_ref else "",
            "tender_reference_number": clean_value(title_ref.group(2)) if title_ref else "",
            "organization_chain": organization,
        }
    return rows


def parse_date(value: str) -> str:
    if not value:
        return ""
    for fmt in ["%d-%b-%Y", "%d-%b-%Y %I:%M %p"]:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def load_text(engine: RapidOCR, image: Path) -> str:
    text_path = OCR_DIR.joinpath(image.stem + ".txt")
    if text_path.exists():
        return text_path.read_text(encoding="utf-8")
    text = ocr_text(engine, image)
    text_path.write_text(text, encoding="utf-8")
    return text


def main(source: Path) -> None:
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    engine = RapidOCR()
    rows = []
    list_rows = {}

    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        match = re.match(r"(.+?)\s+(2024|2025)$", folder.name, flags=re.IGNORECASE)
        if not match:
            continue
        category, year = match.group(1).strip().title(), int(match.group(2))
        images = sorted(folder.glob("*.png"))
        texts = {image: load_text(engine, image) for image in images}
        list_image = next(
            (
                image
                for image in images
                if (
                    re.search(r"AOC\s*Date", texts[image], flags=re.IGNORECASE)
                    and re.search(
                        r"e-Published\s*Date",
                        texts[image],
                        flags=re.IGNORECASE,
                    )
                )
                or len(
                    re.findall(
                        r"\[[0-9]{4}[A-Z0-9_]+\]",
                        texts[image],
                        flags=re.IGNORECASE,
                    )
                )
                >= 5
            ),
            None,
        )
        if list_image:
            list_text = texts[list_image]
            list_rows.update(parse_list(list_text))
        for image in images:
            if image == list_image:
                continue
            text = texts[image]
            row = parse_screenshot(
                text,
                f"{folder.name}/{image.name}",
                category,
                year,
            )
            normalized = normalize_id(row["tender_id"])
            dates = list_rows.get(normalized, {})
            row["published_date"] = parse_date(dates.get("published_date", ""))
            row["award_date"] = parse_date(dates.get("award_date", ""))
            row["list_source_file"] = (
                f"{folder.name}/{list_image.name}" if list_image else ""
            )
            rows.append(row)

    fieldnames = list(rows[0]) if rows else []
    with RAW_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Processed {len(rows)} screenshots -> {RAW_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    source = args.source
    if args.zip:
        extract_dir = ROOT / "data" / "raw_screenshots"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(extract_dir)
        source = extract_dir / "year wise data"
    main(source)
