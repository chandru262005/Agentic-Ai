from langchain_google_genai import ChatGoogleGenerativeAI
import os
import sys
import requests
from bs4 import BeautifulSoup
import re
from file_extr import ExcelDocumentLoader

from dotenv import load_dotenv
load_dotenv()


# Set up Google Gemini client
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
def get():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite",
        temperature=0.3,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        top_k=None,
        top_p=None,
        safety_settings=None,
        api_key=GOOGLE_API_KEY,
    )
    return llm

def clean_text_for_output(text):
    """Clean text to handle Unicode encoding issues on Windows"""
    try:
        # Replace problematic Unicode characters
        text = text.encode('ascii', errors='ignore').decode('ascii')
        return text
    except:
        # If that fails, replace non-ASCII characters with placeholders
        return ''.join(char if ord(char) < 128 else '?' for char in text)

def scrape_website(url):
    """Scrape website content and return as clean text"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Special handling for Wikipedia pages
        if 'wikipedia.org' in url:
            # Focus on the main content area
            main_content = soup.find('div', {'id': 'mw-content-text'}) or soup
            
            # Extract text from paragraphs and lists
            text_parts = []
            for element in main_content.find_all(['p', 'li', 'h1', 'h2', 'h3', 'h4']):
                if element.name in ['h1', 'h2', 'h3', 'h4']:
                    text_parts.append(f"\n{element.get_text().strip()}\n")
                else:
                    text_parts.append(element.get_text().strip())
            
            text = ' '.join(text_parts)
        else:
            # Get text content for non-Wikipedia sites
            text = soup.get_text()
        
        # Clean up text - remove extra whitespace and newlines
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        # Clean text for Windows terminal output
        text = clean_text_for_output(text)
        
        # Increased character limit for better content capture
        return text[:10000]  # Increased from 5000 to 10000 characters
        
    except Exception as e:
        return f"Error scraping website: {str(e)}"

def is_excel_file(text):
    """Check if the input text contains an Excel file path"""
    excel_extensions = ['.xlsx', '.xls']
    return any(ext in text.lower() for ext in excel_extensions)

def extract_excel_file_path(text):
    """Extract Excel file path from text"""
    import re
    # Look for patterns like [Excel file: path] first
    pattern = r'\[Excel file: ([^\]]+)\]'
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    
    # If not found, look for any .xlsx or .xls file path
    words = text.split()
    for word in words:
        if is_excel_file(word):
            return word
    return None

def process_excel_file(file_path, query):
    """Process Excel file and return relevant information based on query"""
    try:
        if not os.path.exists(file_path):
            return f"Excel file not found: {file_path}"
        
        loader = ExcelDocumentLoader(file_path)
        data = loader.load()
        
        if not data:
            return f"Failed to load Excel file: {file_path}"
        
        # Check what the user is asking for
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['summary', 'overview', 'info', 'about']):
            # Return summary
            return loader.get_summary() + "\n\n" + loader.extract_text()[:2000] + "..."
        
        elif any(word in query_lower for word in ['search', 'find', 'look for']):
            # Extract search terms from query
            search_terms = []
            # Simple extraction - look for quoted terms or words after "search", "find", etc.
            words = query.split()
            for i, word in enumerate(words):
                if word.lower() in ['search', 'find', 'look'] and i + 1 < len(words):
                    search_terms.append(words[i + 1])
            
            if not search_terms:
                # If no specific search terms found, return summary
                return loader.get_summary() + "\n\nPlease specify what you'd like to search for."
            
            results = []
            for term in search_terms:
                search_results = loader.search_in_data(term)
                if search_results:
                    results.extend(search_results)
            
            if results:
                return "\n".join(results)
            else:
                return f"No results found for search terms: {', '.join(search_terms)}"
        
        else:
            # Default: return summary and some data
            return loader.get_summary() + "\n\n" + loader.extract_text()[:3000] + "..."
            
    except Exception as e:
        return f"Error processing Excel file: {str(e)}"

def is_url(text):
    """Check if the input text contains a URL"""
    url_pattern = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    return url_pattern.search(text)

def main():
    llm = get()
    # Accept question from command-line argument or stdin
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = sys.stdin.read().strip()
    
    # Check if query contains an Excel file path
    if is_excel_file(query):
        excel_file_path = extract_excel_file_path(query)
        
        if excel_file_path:
            excel_content = process_excel_file(excel_file_path, query)
            # Combine Excel content with LLM for better response
            enhanced_query = f"Based on the following Excel file data, please answer the user's question.\n\nExcel file data:\n{excel_content}\n\nUser question: {query}"
            res = llm.invoke(enhanced_query)
            try:
                print(clean_text_for_output(res.content))
            except:
                print(res.content.encode('ascii', errors='ignore').decode('ascii'))
            return
    
    # Check if query contains a URL
    url_match = is_url(query)
    if url_match:
        url = url_match.group()
        try:
            print(f"Scraping website: {url}")
            website_content = scrape_website(url)
            
            # Combine the original query with scraped content
            enhanced_query = f"Based on the following website content, please answer the user's question.\n\nWebsite content from {url}:\n{website_content}\n\nUser question: {query}"
            res = llm.invoke(enhanced_query)
        except UnicodeEncodeError:
            print("Unicode encoding error occurred while processing website content")
            res = llm.invoke(query)
    else:
        res = llm.invoke(query)
    
    # Clean the response content for safe output
    try:
        print(clean_text_for_output(res.content))
    except:
        print(res.content.encode('ascii', errors='ignore').decode('ascii'))

if __name__ == "__main__":
    main()