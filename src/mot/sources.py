"""Where the MOT files live and how each year's files are laid out."""

from dataclasses import dataclass

BASE_URL = "https://edh-dvsa-data-gov-uk-files-prod.s3.eu-west-1.amazonaws.com"
OLDER_URL = "https://data.dft.gov.uk/anonymised-mot-test/test_data"

RESULT_FILES = {
    2019: "dft_test_result_2019.zip",
    2020: "dft_test_result_2020.zip",
    2021: "dft_test_result_2021.zip",
    2022: "dft_test_result_2022.zip",
    2023: "dft_test_result_2023.zip",
    2024: "dft_test_result_extracts_2024.zip",
    2025: "dft_test_result_extracts_2025.zip",
}
ITEM_FILES = {
    2019: "dft_test_item_2019.zip",
    2020: "dft_test_item_2020.zip",
    2021: "dft_test_item_2021.zip",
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
RESULT_ROWS = {
    2019: 39_310_698,
    2020: 38_594_013,
    2021: 40_380_646,
    2022: 41_632_878,
    2023: 42_216_721,
    2024: 42_637_055,
    2025: 42_728_066,
}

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


# 2022 and 2023: pipes and no quoting, so SWB 88" is a plain value.
# 2021: commas, with inner quotes written as "".
# All other years: commas, with inner quotes written as \".
PIPE = Layout(delimiter="|", quote="", escape="")
COMMA = Layout(delimiter=",", quote='"', escape="\\")
COMMA_DOUBLED = Layout(delimiter=",", quote='"', escape='"')


def layout_for(year: int) -> Layout:
    return {2021: COMMA_DOUBLED, 2022: PIPE, 2023: PIPE}.get(year, COMMA)


def url_for(file: str, year: int) -> str:
    return f"{OLDER_URL if year <= 2021 else BASE_URL}/{file}"
