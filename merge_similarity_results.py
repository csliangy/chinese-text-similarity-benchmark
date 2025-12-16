import os
import pandas as pd

class MergeSimilarityResults:
    def __init__(self, input_folder, output_csv):
        """
        Merge multiple CSV similarity results into a single CSV, joining on file1 and file2.
        Supports files containing multiple algorithm columns (e.g., bm25_cosine, sbert_cosine, hybrid_score).
        
        :param input_folder: Folder containing individual CSV files
        :param output_csv: Full path of the merged CSV to save
        """
        self.input_folder = input_folder
        self.output_csv = output_csv
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)

        # Define final preferred column order
        self.final_columns = [
            "file1",
            "file2",
            "tfidf_cosine",
            "bm25_norm", 
            "sbert_cosine", 
            "simcse_cosine", 
            "sbert_bm25_hybrid", 
            "simcse_bm25_hybrid"
        ]

    def run(self):
        """Run the merge process"""
        csv_files = [f for f in os.listdir(self.input_folder) if f.endswith(".csv")]
        if not csv_files:
            print(f"⚠️ No CSV files found in {self.input_folder}")
            return

        merged_df = None

        for csv_file in csv_files:
            file_path = os.path.join(self.input_folder, csv_file)
            df = pd.read_csv(file_path)

            # --- Identify similarity columns ---
            # Expected structure: file1, file2, <one or more similarity columns>
            candidate_cols = [
                c for c in df.columns
                if c.lower() not in ["file1", "file2"]
            ]

            # Attempt to standardize column names based on known ones
            for col in candidate_cols:
                lower_col = col.lower()
                for known_col in self.final_columns:
                    if known_col != "file1" and known_col != "file2" and known_col in lower_col:
                        df.rename(columns={col: known_col}, inplace=True)
                        break

            # --- Merge with existing dataframe ---
            if merged_df is None:
                merged_df = df
            else:
                merged_df = pd.merge(
                    merged_df,
                    df,
                    on=["file1", "file2"],
                    how="outer"
                )

            print(f"📄 Merged: {csv_file} ({len(candidate_cols)} similarity columns)")

        # --- Reorder columns according to final list ---
        cols_in_data = [c for c in self.final_columns if c in merged_df.columns]
        merged_df = merged_df[cols_in_data]

        # --- Save final merged result ---
        merged_df.to_csv(self.output_csv, index=False, encoding="utf-8-sig")
        print(f"✅ Merged {len(csv_files)} CSV files into {self.output_csv}")
        print(f"✅ Final columns: {cols_in_data}")
