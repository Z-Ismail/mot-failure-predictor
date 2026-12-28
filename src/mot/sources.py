"""Where the MOT files live and how each year's files are laid out."""

from dataclasses import dataclass

BASE_URL = "https://edh-dvsa-data-gov-uk-files-prod.s3.eu-west-1.amazonaws.com"

RESULT_FILES = {
    2022: "dft_test_result_2022.zip",
    2023: "dft_test_result_2023.zip",
    2024: "dft_test_result_extracts_2024.zip",
    2025: "dft_test_result_extracts_2025.zip",
}
ITEM_FILES = {
    2022: "dft_test_item_2022.zip",
    2023: "dft_test_item_2023.zip",
    2024: "dft_test_item_extracts_2024.zip",
    2025: "dft_test_item_extracts_2025.zip",
}
LOOKUP_FILES = {
    "item_detail": "dft_item_detail_extract.csv",
    "item_group": "dft_item_group_extract.csv",
}

# Line counts of the published files, less their headers.
RESULT_ROWS = {2022: 41_632_878, 2023: 42_216_721, 2024: 42_637_055, 2025: 42_728_066}

RESULT_COLUMNS = [
    "test_id",
    "vehicle_id",
    "test_date",
    "test_class_id",
    "test_type",
    "test_result",
    "test_mileage",
    "postcode_area",
    "make",
    "model",
    "colour",
    "fuel_type",
    "cylinder_capacity",
    "first_use_date",
]
ITEM_COLUMNS = ["test_id", "rfr_id", "rfr_type_code", "location_id", "dangerous_mark"]


@dataclass(frozen=True)
class Layout:
    """CSV options for one generation of files."""

    delimiter: str
    quote: str
    escape: str

    def options(self) -> dict[str, str]:
        return {
            "header": "true",
            "sep": self.delimiter,
            "quote": self.quote,
            "escape": self.escape,
            "mode": "FAILFAST",
        }


# Up to 2023: pipes and no quoting, so SWB 88" is a plain value.
# From 2024: commas, with inner quotes written as \" rather than "".
PIPE = Layout(delimiter="|", quote="", escape="")
COMMA = Layout(delimiter=",", quote='"', escape="\\")


def layout_for(year: int) -> Layout:
    return PIPE if year <= 2023 else COMMA
