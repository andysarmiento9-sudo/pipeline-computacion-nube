import os
import io
import ast
import requests
import boto3
import duckdb
import pandas as pd

from dotenv import load_dotenv
from prefect import flow, task


# ============================================================
# CONFIGURATION
# ============================================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

BUCKET_NAME = "anderssonsarmiento"

FOURSQUARE_URL = "https://places-api.foursquare.com/places/search"

LATITUDE = 4.85876
LONGITUDE = -74.05866


# ============================================================
# AWS CLIENT
# ============================================================

def create_s3_client():
    required = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_DEFAULT_REGION"
    ]

    missing = [key for key in required if not os.getenv(key)]

    if missing:
        raise RuntimeError(
            f"Faltan credenciales AWS en .env: {', '.join(missing)}"
        )

    return boto3.client(
        "s3",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
        region_name=os.getenv("AWS_DEFAULT_REGION"),
    )


# ============================================================
# TASK 1 - INGESTION
# ============================================================

@task
def ingest_data():

    print("\n========== INGESTION ==========")

    api_key = os.getenv("FOURSQUARE_API_KEY")

    if not api_key:
        raise RuntimeError(
            "FOURSQUARE_API_KEY no encontrada en el archivo .env"
        )

    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {api_key.strip()}",
        "X-Places-Api-Version": "2025-06-17",
    }

    params = {
        "query": "restaurants",
        "ll": f"{LATITUDE},{LONGITUDE}",
        "limit": 50,
    }

    try:

        response = requests.get(
            FOURSQUARE_URL,
            headers=headers,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        print(
            f"Query successful: "
            f"{len(data.get('results', []))} places found."
        )

    except requests.exceptions.RequestException as e:

        raise RuntimeError(
            f"Error en la API de Foursquare: {e}"
        )

    try:

        df = pd.json_normalize(data["results"])

        df_clean = df[
            [
                "name",
                "location.address",
                "categories",
                "latitude",
                "longitude",
                "distance",
            ]
        ]

    except (KeyError, ValueError) as e:

        raise RuntimeError(
            f"Error en la estructura de datos de Foursquare: {e}"
        )

    os.makedirs("output", exist_ok=True)

    raw_file = "output/restaurants_raw.csv"

    df_clean.to_csv(
        raw_file,
        index=False
    )

    print(
        f"Raw file generated: {raw_file}"
    )

    # Upload Raw file to S3

    try:

        s3 = create_s3_client()

        s3.upload_file(
            raw_file,
            BUCKET_NAME,
            "raw_zone/restaurants_raw.csv"
        )

        print(
            "Raw file uploaded successfully to S3."
        )

    except Exception as e:

        raise RuntimeError(
            f"Error uploading Raw file to S3: {e}"
        )

    return raw_file


# ============================================================
# TASK 2 - DATA QUALITY + OPTIMIZED
# ============================================================

@task
def validate_and_optimize(raw_file):

    print("\n========== DATA QUALITY ==========")

    try:

        df = pd.read_csv(raw_file)

    except FileNotFoundError:

        raise RuntimeError(
            f"Local file not found: {raw_file}"
        )

    df_validated = df.copy()

    df_validated["distance"] = pd.to_numeric(
        df_validated["distance"],
        errors="coerce"
    )

    invalid_mask = (
        df_validated["latitude"].isna()
        | df_validated["longitude"].isna()
        | df_validated["distance"].isna()
        | (df_validated["distance"] < 0)
    )

    invalid_count = invalid_mask.sum()
    total_count = len(df_validated)

    invalid_percentage = (
        invalid_count / total_count
    ) * 100

    print(f"Total records: {total_count}")
    print(f"Invalid records: {invalid_count}")
    print(
        f"Invalid percentage: "
        f"{invalid_percentage:.2f}%"
    )

    if invalid_percentage > 20:

        raise RuntimeError(
            "Data Quality Error: more than 20% "
            "of records are invalid."
        )

    df_validated = df_validated[
        ~invalid_mask
    ].copy()

    print(
        f"Data Quality validation passed. "
        f"{len(df_validated)} valid records."
    )

    # Extract readable category

    def extract_category(value):

        try:

            categories = ast.literal_eval(value)

            if (
                isinstance(categories, list)
                and len(categories) > 0
            ):

                return categories[0].get(
                    "name",
                    "Unknown"
                )

            return "Unknown"

        except (
            ValueError,
            SyntaxError,
            TypeError
        ):

            return "Unknown"

    df_validated["category_name"] = (
        df_validated["categories"]
        .apply(extract_category)
    )

    optimized_file = (
        "output/restaurants_processed.parquet"
    )

    df_validated.to_parquet(
        optimized_file,
        engine="pyarrow",
        index=False
    )

    print(
        f"Optimized file generated: "
        f"{optimized_file}"
    )

    # Upload Optimized file to S3

    try:

        s3 = create_s3_client()

        s3.upload_file(
            optimized_file,
            BUCKET_NAME,
            "optimized_zone/restaurants_processed.parquet"
        )

        print(
            "Optimized file uploaded successfully to S3."
        )

    except Exception as e:

        raise RuntimeError(
            f"Error uploading Optimized file: {e}"
        )

    return optimized_file


# ============================================================
# TASK 3 - CONSUMPTION
# ============================================================

@task
def generate_consumption(optimized_file):

    print("\n========== CONSUMPTION ==========")

    con = duckdb.connect()

    try:

        query = f"""
            SELECT
                category_name,
                COUNT(*) AS total_restaurants,
                ROUND(
                    AVG(distance),
                    2
                ) AS average_distance
            FROM '{optimized_file}'
            GROUP BY category_name
            ORDER BY total_restaurants DESC
        """

        kpis = con.execute(query).df()

        print(kpis)

    except Exception as e:

        raise RuntimeError(
            f"Error generating Consumption KPIs: {e}"
        )

    finally:

        con.close()

    consumption_file = (
        "output/category_kpis.parquet"
    )

    kpis.to_parquet(
        consumption_file,
        engine="pyarrow",
        index=False
    )

    try:

        s3 = create_s3_client()

        s3.upload_file(
            consumption_file,
            BUCKET_NAME,
            "consumption_zone/category_kpis.parquet"
        )

        print(
            "Consumption file uploaded successfully to S3."
        )

    except Exception as e:

        raise RuntimeError(
            f"Error uploading Consumption file: {e}"
        )

    return consumption_file


# ============================================================
# TASK 4 - FINOPS VERIFICATION
# ============================================================

@task
def verify_s3_sizes():

    print("\n========== FINOPS VERIFICATION ==========")

    try:

        s3 = create_s3_client()

        response = s3.list_objects_v2(
            Bucket=BUCKET_NAME
        )

        for obj in response.get(
            "Contents",
            []
        ):

            print(
                f"{obj['Key']} : "
                f"{obj['Size']} bytes"
            )

    except Exception as e:

        raise RuntimeError(
            f"Error verifying S3 objects: {e}"
        )


# ============================================================
# PREFECT FLOW
# ============================================================

@flow(
    name="restaurants-data-pipeline"
)
def restaurants_pipeline():

    print("\n")
    print("==========================================")
    print("      RESTAURANTS DATA PIPELINE")
    print("==========================================")

    try:

        raw_file = ingest_data()

        optimized_file = validate_and_optimize(
            raw_file
        )

        generate_consumption(
            optimized_file
        )

        verify_s3_sizes()

        print("\n==========================================")
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("==========================================")

    except Exception as e:

        print("\n==========================================")
        print("PIPELINE FAILED")
        print("==========================================")

        print(
            f"Error: {e}"
        )

        raise


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    restaurants_pipeline()