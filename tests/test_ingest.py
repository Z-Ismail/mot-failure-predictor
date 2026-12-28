import pytest

from mot import ingest
from mot.jobs import _replace_year

HEAD = (
    "test_id,vehicle_id,test_date,test_class_id,test_type,test_result,test_mileage,"
    "postcode_area,make,model,colour,fuel_type,cylinder_capacity,first_use_date"
)


def test_old_files_use_pipes_and_plain_quote_marks(spark, tmp_path):
    row = '1|10|2022-01-04|4|NT|P|79602|CV|LAND ROVER|SWB 88"|GREEN|PE|2250|1969-10-22'
    (tmp_path / "a.csv").write_text(HEAD.replace(",", "|") + "\n" + row + "\n")
    got = ingest.read_results(spark, str(tmp_path), 2022).first()
    assert (got.model, got.colour, got.source_year) == ('SWB 88"', "GREEN", 2022)


def test_new_files_escape_quote_marks_with_a_backslash(spark, tmp_path):
    rows = [
        r'1,10,2024-06-24,4,RT,P,36074,IP,LAND ROVER,"SERIES III 88\" 1/2 TON",GREEN,PE,2250,'
        "1982-12-31,2024-06-24T13:36:41.000Z",
        '2,11,2024-01-26,4,NT,P,413459,M,"IVECO ,MOTORHOME",DAILY,WHITE,DI,2287,'
        "2016-07-27,2024-01-26T17:05:55.000Z",
        "3,12,2024-08-21,4,NT,P,64406,TA,BMW,R60\\3,BLACK,PE,599,"
        "1961-11-25,2024-08-21T14:12:13.000Z",
    ]
    (tmp_path / "a.csv").write_text(HEAD + ",completed_date\n" + "\n".join(rows) + "\n")
    got = ingest.read_results(spark, str(tmp_path), 2024).orderBy("test_id").collect()
    assert [r.model for r in got] == ['SERIES III 88" 1/2 TON', "DAILY", "R60\\3"]
    assert got[1].make == "IVECO ,MOTORHOME"


def test_files_from_2021_double_their_inner_quote_marks(spark, tmp_path):
    names = ",".join(f'"{n}"' for n in HEAD.split(","))
    row = '1,10,"2021-01-01","4","NT","P","146500","LU","LAND ROVER","SERIES 3 88""","BLUE","DI",'
    (tmp_path / "a.csv").write_text(f'{names}\n{row}"1686","1979-09-29"\n')
    got = ingest.read_results(spark, str(tmp_path), 2021).first()
    assert (got.model, got.colour, got.first_use_date) == ('SERIES 3 88"', "BLUE", "1979-09-29")


def test_files_from_2019_mix_blank_and_stray_marks(spark, tmp_path):
    rows = [
        r"1,10,2019-01-01,4,NT,P,47108,LL,NISSAN,SUNNY GTI\R,WHITE,PE,1998,1992-07-29",
        r'2,11,2019-01-01,4,NT,F,,LL,LAND ROVER,"88\"",GREEN,DI,"",1969-07-29',
    ]
    (tmp_path / "a.csv").write_text(HEAD + "\n" + "\n".join(rows) + "\n")
    got = ingest.read_results(spark, str(tmp_path), 2019).orderBy("test_id").collect()
    assert [r.model for r in got] == ["SUNNY GTI\\R", '88"']
    assert got[1].first_use_date == "1969-07-29"


@pytest.mark.parametrize(
    ("year", "text"),
    [
        (2023, "test_id|rfr_id|rfr_type_code|location_id|dangerous_mark\n7|30305|A|7|\n"),
        (
            2024,
            "test_id,rfr_id,rfr_type_code,mot_test_rfr_location_type_id,dangerous_mark,"
            "completed_date\n7,30305,A,7,,2024-01-01T10:59:12.000Z\n",
        ),
    ],
)
def test_defect_files_end_up_with_the_same_columns(spark, tmp_path, year, text):
    (tmp_path / "a.csv").write_text(text)
    got = ingest.read_items(spark, str(tmp_path), year).first().asDict()
    assert got == {
        "test_id": "7",
        "rfr_id": "30305",
        "rfr_type_code": "A",
        "location_id": "7",
        "dangerous_mark": None,
        "source_year": year,
    }


def test_loading_a_year_twice_adds_no_rows_and_leaves_other_years(spark):
    def year(y, n):
        return spark.createDataFrame([(i, y) for i in range(n)], "test_id INT, source_year INT")

    spark.sql("CREATE DATABASE IF NOT EXISTS reruns")
    for y, n in ((2022, 3), (2023, 4), (2022, 3)):
        _replace_year(year(y, n), "reruns.t", y)
    counts = {
        r.source_year: r["count"]
        for r in spark.table("reruns.t").groupBy("source_year").count().collect()
    }
    assert counts == {2022: 3, 2023: 4}
