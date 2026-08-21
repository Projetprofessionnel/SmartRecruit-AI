"""Extrait le texte du PDF demo par page pour vérifier la structure."""
import fitz

doc = fitz.open("rapport_demo.pdf")
page_count = doc.page_count
print("PAGES:", page_count)
for i in range(page_count):
    text = doc.load_page(i).get_text()
    print(f"--- PAGE {i + 1} ---")
    print(text)
doc.close()
