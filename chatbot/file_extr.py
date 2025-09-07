import pandas as pd
import os
from typing import List, Dict, Any

class ExcelDocumentLoader:
    """
    Document loader for Excel (.xlsx, .xls) files
    Extracts data from all sheets and converts to readable text format
    """
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.data = {}
        self.text_content = ""
        
    def load(self) -> Dict[str, Any]:
        """
        Load Excel file and extract all data
        Returns dictionary with sheet names as keys and data as values
        """
        try:
            # Check if file exists
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"File not found: {self.file_path}")
            
            # Load all sheets from Excel file
            excel_file = pd.ExcelFile(self.file_path)
            
            for sheet_name in excel_file.sheet_names:
                # Read each sheet
                df = pd.read_excel(self.file_path, sheet_name=sheet_name)
                self.data[sheet_name] = df
                
            return self.data
            
        except Exception as e:
            print(f"Error loading Excel file: {str(e)}")
            return {}
    
    def extract_text(self) -> str:
        """
        Extract all data as formatted text string
        """
        if not self.data:
            self.load()
        
        text_parts = []
        text_parts.append(f"EXCEL FILE: {os.path.basename(self.file_path)}")
        text_parts.append("=" * 50)
        
        for sheet_name, df in self.data.items():
            text_parts.append(f"\nSHEET: {sheet_name}")
            text_parts.append("-" * 30)
            
            # Add basic info about the sheet
            text_parts.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
            text_parts.append(f"Column Names: {', '.join(df.columns.tolist())}")
            text_parts.append("")
            
            # Convert dataframe to string representation
            # Limit to first 100 rows to avoid too much data
            if len(df) > 100:
                df_display = df.head(100)
                text_parts.append("DATA (First 100 rows):")
                text_parts.append(df_display.to_string(index=False))
                text_parts.append(f"\n... and {len(df) - 100} more rows")
            else:
                text_parts.append("DATA:")
                text_parts.append(df.to_string(index=False))
            
            text_parts.append("\n" + "=" * 50)
        
        self.text_content = "\n".join(text_parts)
        return self.text_content
    
    def get_summary(self) -> str:
        """
        Get a content summary of the Excel file data (information only, no metadata)
        """
        if not self.data:
            self.load()
        
        summary_parts = []
        
        # Analyze actual data content across all sheets
        for sheet_name, df in self.data.items():
            if df.empty:
                continue
                
            # Extract key information from the data itself
            summary_parts.append(f"Data Content Analysis:")
            
            # Analyze columns and their content
            for col in df.columns:
                col_data = df[col].dropna()
                if not col_data.empty:
                    # Get data type and sample values
                    if col_data.dtype == 'object':
                        unique_vals = col_data.unique()[:5]  # First 5 unique values
                        summary_parts.append(f"- {col}: Contains text data like {', '.join(map(str, unique_vals))}")
                    elif col_data.dtype in ['int64', 'float64']:
                        min_val = col_data.min()
                        max_val = col_data.max()
                        avg_val = col_data.mean()
                        summary_parts.append(f"- {col}: Numeric data ranging from {min_val} to {max_val} (average: {avg_val:.2f})")
                    elif col_data.dtype == 'datetime64[ns]':
                        date_range = f"{col_data.min()} to {col_data.max()}"
                        summary_parts.append(f"- {col}: Date data spanning {date_range}")
                    else:
                        sample_vals = col_data.head(3).tolist()
                        summary_parts.append(f"- {col}: Contains {', '.join(map(str, sample_vals))}")
            
            # Add key insights from the data
            summary_parts.append("\nKey Data Insights:")
            
            # Look for patterns or interesting data points
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
            if len(numeric_cols) > 0:
                total_numeric_entries = df[numeric_cols].count().sum()
                summary_parts.append(f"- Contains {total_numeric_entries} numeric data points")
                
                # Check for totals or sums
                for col in numeric_cols:
                    col_sum = df[col].sum()
                    if col_sum != 0:
                        summary_parts.append(f"- Total {col}: {col_sum}")
            
            # Look for text patterns
            text_cols = df.select_dtypes(include=['object']).columns
            for col in text_cols:
                unique_count = df[col].nunique()
                if unique_count > 0:
                    summary_parts.append(f"- {col} has {unique_count} different categories/entries")
        
        if not summary_parts:
            return "No meaningful data content found in the Excel file."
        
        return "\n".join(summary_parts)
    
    def get_sheet_data(self, sheet_name: str) -> pd.DataFrame:
        """
        Get data from a specific sheet
        """
        if not self.data:
            self.load()
        
        return self.data.get(sheet_name, pd.DataFrame())
    
    def search_in_data(self, search_term: str) -> List[str]:
        """
        Search for a term in all sheets and return matching rows
        """
        if not self.data:
            self.load()
        
        results = []
        search_term = search_term.lower()
        
        for sheet_name, df in self.data.items():
            # Convert all data to string and search
            df_str = df.astype(str)
            mask = df_str.apply(lambda x: x.str.lower().str.contains(search_term, na=False)).any(axis=1)
            matching_rows = df[mask]
            
            if not matching_rows.empty:
                results.append(f"Found in sheet '{sheet_name}':")
                results.append(matching_rows.to_string(index=False))
                results.append("")
        
        return results

def main():
    """
    Example usage of ExcelDocumentLoader
    """
    # Example usage
    file_path = input("Enter the path to your Excel file: ").strip()
    
    if not file_path:
        print("No file path provided")
        return
    
    loader = ExcelDocumentLoader(file_path)
    
    print("Loading Excel file...")
    data = loader.load()
    
    if data:
        print("\n" + loader.get_summary())
        
        choice = input("\nWhat would you like to do?\n1. View all data\n2. Search for specific term\n3. View specific sheet\nEnter choice (1-3): ")
        
        if choice == "1":
            print("\n" + loader.extract_text())
        
        elif choice == "2":
            search_term = input("Enter search term: ")
            results = loader.search_in_data(search_term)
            if results:
                print("\nSearch Results:")
                print("\n".join(results))
            else:
                print("No results found.")
        
        elif choice == "3":
            sheet_name = input("Enter sheet name: ")
            sheet_data = loader.get_sheet_data(sheet_name)
            if not sheet_data.empty:
                print(f"\nData from sheet '{sheet_name}':")
                print(sheet_data.to_string(index=False))
            else:
                print("Sheet not found or empty.")
    
    else:
        print("Failed to load Excel file.")

if __name__ == "__main__":
    # Create an ExcelDocumentLoader object
    excel_loader = ExcelDocumentLoader("Daily_Income_Expenditure_2025.xlsx")
    
    # Object is ready to use
    print("ExcelDocumentLoader object created successfully!")
    
