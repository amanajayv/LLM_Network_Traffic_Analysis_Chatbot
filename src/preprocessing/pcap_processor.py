import pandas as pd
import os


def process_network_csv(file_path, output_path):
    print(f"🕵️‍♂️ Analysis started on CSV: {file_path}")

    if not os.path.exists(file_path):
        print(f"❌ ERROR: File not found at {file_path}")
        return

    try:
        # 1. Read the CSV file
        df = pd.read_csv(file_path)

        # Clean column names (remove spaces)
        df.columns = df.columns.str.strip()

        print("✅ Columns found in file:", df.columns.tolist())

        # 2. Dynamic Sentence Creation
        # We check what columns exist and build the sentence based on that
        def create_sentence(row):
            parts = []

            # Add IP info if available
            if "Source IP" in row and "Destination IP" in row:
                parts.append(
                    f"Source: {row['Source IP']} -> Dest: {row['Destination IP']}"
                )

            # Add Port info (Key feature for DDoS)
            if "Destination Port" in row:
                parts.append(f"Dest Port: {row['Destination Port']}")

            # Add Traffic Volume info (Key feature for DDoS)
            if "Total Fwd Packets" in row:
                parts.append(f"Packets Sent: {row['Total Fwd Packets']}")
            if "Flow Duration" in row:
                parts.append(f"Duration: {row['Flow Duration']}")

            # Add the Label (Benign or Attack)
            if "Label" in row:
                parts.append(f"Traffic Label: {row['Label']}")

            return ", ".join(parts)

        print("⚙️ Creating text descriptions (handling missing columns)...")

        # Process a subset first for speed (First 2000 rows)
        df_small = df.head(2000).copy()
        df_small["text_description"] = df_small.apply(create_sentence, axis=1)

        # 3. Save only what we need
        # We save the text_description and the Label
        final_df = df_small[["text_description", "Label"]]

        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))

        final_df.to_csv(output_path, index=False)
        print(f"💾 Success! Saved {len(final_df)} rows to: {output_path}")
        print("--- Example Data ---")
        print(final_df["text_description"].iloc[0])

    except Exception as e:
        print(f"❌ Error processing CSV: {e}")
        # Print the first row to help debug if it fails again
        try:
            print("First row data:", df.iloc[0].to_dict())
        except:
            pass


if __name__ == "__main__":
    base_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    # YOUR FILE NAME
    raw_filename = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    input_file = os.path.join(base_dir, "data", "raw", raw_filename)
    output_file = os.path.join(base_dir, "data", "processed", "network_traffic.csv")

    process_network_csv(input_file, output_file)
