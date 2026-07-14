import os
import pandas as pd
from preprocessing import TextPipeline

def run_menu():
    pipeline = TextPipeline()
    
    while True:
        print("\n=== TEXT PREPROCESSING PIPELINE MENU ===")
        print("1. Process Single Text Entry (With Detailed Logging & Comparisons)")
        print("2. Batch Process Dataset File (Export output to CSV)")
        print("3. Exit Pipeline System")
        
        choice = input("Choose an option (1-3): ").strip()
        
        if choice == '1':
            user_text = input("\nEnter your sentence to clean and tokenize: ")
            
            # Run the system with full step-by-step logging enabled!
            lemmatized_output = pipeline.process_pipeline(user_text, show_log=True)
            
            # Run Bonus Stemming for direct side-by-side comparison
            cleaned = pipeline.clean_text(user_text)
            tokens = pipeline.custom_tokenize(cleaned)
            no_stopwords = pipeline.remove_stopwords(tokens)
            stemmed_output = pipeline.stem_tokens(no_stopwords)
            
            # Print explicit comparisons requested by the task requirements
            print("\n" + "#"*25 + " FINAL COMPARISON REPORT " + "#"*25)
            print(f"Original Raw Input : \"{user_text}\"")
            print(f"Final Pipeline Result : {lemmatized_output}")
            print(f"Bonus Stemming Result : {stemmed_output}")
            print("-" * 75)
            print("Note: Lemmatization changes 'running' to 'run' (real word), whereas")
            print("      Stemming cuts suffixes algorithmically, which can result in non-words.")
            print("#"*75)

        elif choice == '2':
            csv_path = 'dataset.csv'
            if not os.path.exists(csv_path):
                print(f"\n[Error]: '{csv_path}' not found! Please create it first.")
                continue
                
            print(f"\nReading sentences from '{csv_path}'...")
            df = pd.read_csv(csv_path)
            
            if 'ReviewText' not in df.columns:
                print("[Error]: CSV must contain a column named 'ReviewText'.")
                continue
            
            # Process all rows inside the dataset
            processed_results = []
            for text in df['ReviewText']:
                processed_results.append(str(pipeline.process_pipeline(text, show_log=False)))
            
            # Append output column and export data back to file
            df['Cleaned_Tokens'] = processed_results
            output_filename = 'processed_dataset.csv'
            df.to_csv(output_filename, index=False)
            
            print(f"Success! Processed dataset successfully exported to '{output_filename}'.")
            
        elif choice == '3':
            print("\nExiting Pipeline System. Goodbye!")
            break
        else:
            print("\nInvalid input selection. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    run_menu()