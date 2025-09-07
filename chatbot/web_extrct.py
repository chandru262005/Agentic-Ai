import requests
from bs4 import BeautifulSoup
import re
import os
from typing import Dict, List, Any
from urllib.parse import urlparse, urljoin

class WebContentExtractor:
    """
    Web content extractor for scraping and processing website content
    Extracts text, links, and other relevant information from web pages
    """
    
    def __init__(self, url: str):
        self.url = url
        self.content = ""
        self.soup = None
        self.title = ""
        self.links = []
        self.text_content = ""
        self.metadata = {}
        
    def extract_content(self) -> Dict[str, Any]:
        """
        Extract all content from the website
        Returns dictionary with extracted data
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(self.url, headers=headers, timeout=10)
            response.raise_for_status()
            
            self.soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title_tag = self.soup.find('title')
            self.title = title_tag.get_text().strip() if title_tag else "No title found"
            
            # Extract metadata
            self._extract_metadata()
            
            # Extract main content
            self._extract_text_content()
            
            # Extract links
            self._extract_links()
            
        
            
            return {
                "url": self.url,
                "title": self.title,
                "text_content": self.text_content,
                "links": self.links,
            
                "metadata": self.metadata
            }
            
        except Exception as e:
            return {"error": f"Failed to extract content from {self.url}: {str(e)}"}
    
    def _extract_metadata(self):
        """Extract meta tags and other metadata"""
        self.metadata = {
            "description": "",
            "keywords": "",
            "author": "",
            "language": ""
        }
        
        # Description
        desc_tag = self.soup.find('meta', attrs={'name': 'description'})
        if desc_tag:
            self.metadata["description"] = desc_tag.get('content', '')
        
        # Keywords
        keywords_tag = self.soup.find('meta', attrs={'name': 'keywords'})
        if keywords_tag:
            self.metadata["keywords"] = keywords_tag.get('content', '')
        
        # Author
        author_tag = self.soup.find('meta', attrs={'name': 'author'})
        if author_tag:
            self.metadata["author"] = author_tag.get('content', '')
        
        # Language
        html_tag = self.soup.find('html')
        if html_tag:
            self.metadata["language"] = html_tag.get('lang', '')
    
    def _extract_text_content(self):
        """Extract clean text content from the webpage with content limits"""
        if not self.soup:
            return
        
        # Remove script and style elements
        for script in self.soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Special handling for different website types
        if 'wikipedia.org' in self.url:
            # Focus on the main content area for Wikipedia
            main_content = self.soup.find('div', {'id': 'mw-content-text'}) or self.soup
            
            # Extract text from paragraphs and lists, focusing on meaningful content
            text_parts = []
            elements = main_content.find_all(['p', 'li', 'h1', 'h2', 'h3', 'h4'])
            
            # Process elements and filter out very short ones
            for i, element in enumerate(elements):
                if i >= 50:  # Increased limit to 50 elements
                    break
                    
                text = element.get_text().strip()
                
                # Skip very short elements (likely navigation or formatting)
                if len(text) < 10:
                    continue
                    
                if element.name in ['h1', 'h2', 'h3', 'h4']:
                    text_parts.append(f"\n{text}\n")
                else:
                    text_parts.append(text)
                
                # Stop if we have enough content (about 2000 characters)
                current_text = ' '.join(text_parts)
                if len(current_text) > 2000:
                    break
            
            self.text_content = ' '.join(text_parts)
        else:
            # Get text content for other sites
            # Focus on main content areas
            main_selectors = ['main', '[role="main"]', '.main-content', '.content', 'article']
            main_content = None
            
            for selector in main_selectors:
                main_content = self.soup.select_one(selector)
                if main_content:
                    break
            
            if not main_content:
                main_content = self.soup
            
            # Extract text from main paragraphs only (limit content)
            text_parts = []
            paragraphs = main_content.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
            
            for i, p in enumerate(paragraphs):
                if i >= 30:  # Increased limit to 30 paragraphs/headings
                    break
                    
                text = p.get_text().strip()
                
                # Skip very short paragraphs (likely navigation or formatting)
                if len(text) < 15:
                    continue
                    
                text_parts.append(text)
                
                # Stop if we have enough content (about 2000 characters)
                current_text = ' '.join(text_parts)
                if len(current_text) > 2000:
                    break
            
            if not text_parts:  # Fallback if no paragraphs found
                self.text_content = main_content.get_text()[:2000]
            else:
                self.text_content = ' '.join(text_parts)
        
        # Clean up text - remove extra whitespace and newlines
        lines = (line.strip() for line in self.text_content.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        self.text_content = ' '.join(chunk for chunk in chunks if chunk)
        
        # Limit final content to maximum 2000 characters
        if len(self.text_content) > 2000:
            self.text_content = self.text_content[:2000] + "..."
        
        # Clean text for Windows terminal output
        self.text_content = self._clean_text_for_output(self.text_content)
    
    def _extract_links(self):
        """Extract limited number of links from the webpage"""
        if not self.soup:
            return
        
        self.links = []
        link_count = 0
        max_links = 5  # Limit to first 20 meaningful links
        
        for link in self.soup.find_all('a', href=True):
            if link_count >= max_links:
                break
                
            href = link['href']
            text = link.get_text().strip()
            
            # Skip empty links or just anchors
            if not text or href.startswith('#'):
                continue
            
            # Convert relative URLs to absolute
            absolute_url = urljoin(self.url, href)
            
            # Skip javascript links and mailto links
            if href.startswith(('javascript:', 'mailto:')):
                continue
            
            if text and href:
                self.links.append({
                    "text": text[:100],  # Limit link text length
                    "url": absolute_url,
                    "relative_url": href
                })
                link_count += 1
    
    
    
    def _clean_text_for_output(self, text):
        """Clean text to handle Unicode encoding issues on Windows"""
        try:
            # Replace problematic Unicode characters
            text = text.encode('ascii', errors='ignore').decode('ascii')
            return text
        except:
            # If that fails, replace non-ASCII characters with placeholders
            return ''.join(char if ord(char) < 128 else '?' for char in text)
    
    def get_summary(self) -> str:
        """Get a concise summary of the extracted content"""
        if not self.text_content:
            self.extract_content()
        
        summary_parts = []
        summary_parts.append(f"Website: {self.url}")
        summary_parts.append(f"Title: {self.title}")
        
        if self.metadata.get("description"):
            desc = self.metadata['description'][:200] + "..." if len(self.metadata['description']) > 200 else self.metadata['description']
            summary_parts.append(f"Description: {desc}")
        
        summary_parts.append(f"Content Length: {len(self.text_content)} characters (limited)")
        summary_parts.append(f"Links Found: {len(self.links)} (max 20)")

        
        # Add a preview of content (first 300 characters for more concise summary)
        if self.text_content:
            preview = self.text_content[:300] + "..." if len(self.text_content) > 300 else self.text_content
            summary_parts.append(f"\nContent Preview:\n{preview}")
        
        return "\n".join(summary_parts)
    
    def get_text_content(self, max_length: int = None) -> str:
        """Get the extracted text content with optional length limit"""
        if not self.text_content:
            self.extract_content()
        
        if max_length and len(self.text_content) > max_length:
            return self.text_content[:max_length] + "..."
        
        return self.text_content
    
    def search_in_content(self, search_term: str) -> List[str]:
        """Search for a term in the extracted content"""
        if not self.text_content:
            self.extract_content()
        
        results = []
        search_term = search_term.lower()
        
        # Split content into sentences for context
        sentences = re.split(r'[.!?]+', self.text_content)
        
        for sentence in sentences:
            if search_term in sentence.lower():
                results.append(sentence.strip())
        
        return results
    
    def get_links_by_text(self, search_text: str) -> List[Dict[str, str]]:
        """Find links containing specific text"""
        if not self.links:
            self.extract_content()
        
        matching_links = []
        search_text = search_text.lower()
        
        for link in self.links:
            if search_text in link['text'].lower():
                matching_links.append(link)
        
        return matching_links

def main():
    """
    Example usage of WebContentExtractor
    """
    # Example usage
    url = input("Enter the URL to extract content from: ").strip()
    
    if not url:
        print("No URL provided")
        return
    
    # Add http:// if not present
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    
    extractor = WebContentExtractor(url)
    
    print("Extracting content from website...")
    data = extractor.extract_content()
    
    if "error" in data:
        print(f"Error: {data['error']}")
        return
    
    print("\n" + extractor.get_summary())
    
    choice = input("\nWhat would you like to do?\n1. View full content\n2. Search for specific term\n3. View links\n4. View images\nEnter choice (1-4): ")
    
    if choice == "1":
        print("\nFull Content:")
        print(extractor.get_text_content())
    
    elif choice == "2":
        search_term = input("Enter search term: ")
        results = extractor.search_in_content(search_term)
        if results:
            print(f"\nFound {len(results)} matches:")
            for i, result in enumerate(results, 1):
                print(f"{i}. {result}")
        else:
            print("No matches found.")
    
    elif choice == "3":
        links = extractor.links
        if links:
            print(f"\nFound {len(links)} links:")
            for i, link in enumerate(links[:20], 1):  # Show first 20 links
                print(f"{i}. {link['text']} -> {link['url']}")
            if len(links) > 20:
                print(f"... and {len(links) - 20} more links")
        else:
            print("No links found.")
    
    
if __name__ == "__main__":
    # Create a WebContentExtractor object
    web_extractor = WebContentExtractor("https://example.com")
    
    # Object is ready to use
    print("WebContentExtractor object created successfully!")
    print("Available methods:")
    print("- extract_content(): Extract all content from the URL")
    print("- get_summary(): Get a summary of the extracted content")
    print("- get_text_content(): Get the cleaned text content")
    print("- search_in_content(term): Search for specific terms")
    print("- get_links_by_text(text): Find links containing specific text")
