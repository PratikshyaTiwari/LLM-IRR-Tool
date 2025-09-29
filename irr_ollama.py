import pandas as pd
import numpy as np
import ollama
import krippendorff
import logging
import json
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def read_record_description(file_path):
    """Read the description of records from a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        logger.error(f"Record description file {file_path} not found.")
        raise
    except Exception as e:
        logger.error(f"Error reading record description: {e}")
        raise

def read_taxonomy(file_path):
    """Read taxonomy categories and descriptions from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        if 'Category' not in df.columns or 'Description' not in df.columns:
            raise ValueError("CSV must contain 'Category' and 'Description' columns.")
        return df[['Category', 'Description']].to_dict('records')
    except FileNotFoundError:
        logger.error(f"Taxonomy file {file_path} not found.")
        raise
    except Exception as e:
        logger.error(f"Error reading taxonomy: {e}")
        raise

def read_llm_list(file_path):
    """Read list of LLMs from a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        logger.error(f"LLM list file {file_path} not found.")
        raise
    except Exception as e:
        logger.error(f"Error reading LLM list: {e}")
        raise

def generate_records(record_description, num_records, llm_model):
    """Generate example records using an LLM."""
    prompt = (
    f"Based on the following description, generate {num_records} example records. "
    f"Each record should be a brief description (2-3 sentences) of an incident or observation. "
    f"Return ONLY a valid JSON array. Do not add any explanation, no markdown, no text, only pure JSON array.\n\n"
    f"Description:\n{record_description}"
)
    try:
        response = ollama.generate(model=llm_model, prompt=prompt)
        records = json.loads(response['response'])

        if not isinstance(records, list):
            raise ValueError(f"Expected a list of records, got {type(records)}.")

        if len(records) < num_records:
            logger.warning(f"Expected {num_records} records, but only got {len(records)}. Continuing with available records.")

        return records

    except Exception as e:
        logger.error(f"Error generating records with {llm_model}: {e}")
        raise


def classify_record(record, taxonomy, llm_model):
    """Classify a record using an LLM based on the taxonomy."""
    taxonomy_str = "\n".join([f"- {t['Category']}: {t['Description']}" for t in taxonomy])
    prompt = (
        f"Classify the following record into one of the provided categories. "
        f"Return only the category name.\n\nRecord:\n{record}\n\nCategories:\n{taxonomy_str}"
    )
    try:
        response = ollama.generate(model=llm_model, prompt=prompt)
        category = response['response'].strip()
        if category not in [t['Category'] for t in taxonomy]:
            logger.warning(f"Invalid category '{category}' for record: {record}")
            return None
        return category
    except Exception as e:
        logger.error(f"Error classifying record with {llm_model}: {e}")
        return None

def compute_fleiss_kappa(classifications, categories):
    """Compute Fleiss' Kappa for inter-rater reliability."""
    # Create a matrix: rows = records, columns = categories, values = number of raters assigning each category
    data = np.zeros((len(classifications), len(categories)))
    for i, record_classifications in enumerate(classifications):
        for cat in record_classifications:
            if cat is not None:
                cat_idx = categories.index(cat)
                data[i, cat_idx] += 1
    try:
        kappa = krippendorff.alpha(data, level_of_measurement='nominal')
        return kappa
    except Exception as e:
        logger.error(f"Error computing Fleiss' Kappa: {e}")
        return None

def main():
    # User inputs
    record_desc_file = r"C:\Users\Pratikshya Tiwari\OneDrive - University Of Houston\Documents\rag_excel_ollama\NEWDESCRIPTION.txt"
    taxonomy_file = r"C:\Users\Pratikshya Tiwari\OneDrive - University Of Houston\Documents\rag_excel_ollama\taxonomynew.csv"
    llm_list_file = r"C:\Users\Pratikshya Tiwari\OneDrive - University Of Houston\Documents\rag_excel_ollama\llm list.txt"
    num_records = int(input("Enter the number of records to generate: "))
    generator_llm = input("Enter the LLM to use for record generation (e.g., llama3): ")

    # Read input files
    logger.info("Reading input files...")
    record_description = read_record_description(record_desc_file)
    taxonomy = read_taxonomy(taxonomy_file)
    llm_models = read_llm_list(llm_list_file)

    # Generate records
    logger.info(f"Generating {num_records} records using {generator_llm}...")
    records = generate_records(record_description, num_records, generator_llm)

    # Classify records with each LLM
    logger.info("Classifying records...")
    classifications = []
    for record in records:
        record_classifications = []
        for llm in llm_models:
            category = classify_record(record, taxonomy, llm)
            record_classifications.append(category)
        classifications.append(record_classifications)

    # Save records and classifications
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # Save records
    records_df = pd.DataFrame({"Record": records})
    records_df.to_csv(f"{output_dir}/records_{timestamp}.csv", index=False)

    # Save classifications
    classifications_df = pd.DataFrame(
        classifications,
        columns=[f"LLM_{llm}" for llm in llm_models]
    )
    classifications_df.to_csv(f"{output_dir}/classifications_{timestamp}.csv", index=False)

    # Compute inter-rater reliability
    categories = [t['Category'] for t in taxonomy]
    kappa = compute_fleiss_kappa(classifications, categories)
    if kappa is not None:
        logger.info(f"Fleiss' Kappa: {kappa:.3f}")
        print(f"Inter-rater reliability (Fleiss' Kappa): {kappa:.3f}")
        print("Interpretation:")
        if kappa < 0.20:
            print("Poor agreement")
        elif kappa < 0.40:
            print("Fair agreement")
        elif kappa < 0.60:
            print("Moderate agreement")
        elif kappa < 0.80:
            print("Substantial agreement")
        else:
            print("Almost perfect agreement")
    else:
        print("Unable to compute Fleiss' Kappa due to errors.")

    print(f"Records saved to: {output_dir}/records_{timestamp}.csv")
    print(f"Classifications saved to: {output_dir}/classifications_{timestamp}.csv")

if __name__ == "__main__":
    main()
