import fitz
import os
import sys

# Create a 3-page test PDF with distinct topics on each page
pdf_path = os.path.abspath("./test_multipage_doc.pdf")
doc = fitz.open()

# Page 1 content
page1 = doc.new_page()
page1.insert_text((50, 50), """
Title: Overview of Quantum Computing Systems
Page 1 Details:
Quantum computing harnesses quantum mechanics phenomena such as superposition and entanglement.
Qubits serve as the fundamental unit of quantum information. Unlike classical bits which represent 0 or 1,
qubits can exist in a superposition of both states simultaneously. Quantum gates operate on qubit registers
to perform complex calculations impossible for traditional supercomputers.
""")

# Page 2 content
page2 = doc.new_page()
page2.insert_text((50, 50), """
Title: Advanced Jet Engine Thermodynamics
Page 2 Details:
Turbine blade cooling in modern jet engines is critical for high-efficiency operation.
Thermal barrier coatings (TBC) composed of yttria-stabilized zirconia provide insulating protection.
Internal cooling channels utilize compressor bleed air to maintain structural integrity under temperatures
exceeding 1,500 degrees Celsius in high-pressure turbine sections.
""")

# Page 3 content
page3 = doc.new_page()
page3.insert_text((50, 50), """
Title: Architectural Marvels of Ancient Rome
Page 3 Details:
The Colosseum and Pantheon represent monumental Roman engineering achievements.
The invention of Roman concrete (opus caementicium) using volcanic ash from Pozzuoli allowed durable arches
and domes. The Pax Romana era under Augustus fostered massive infrastructure development including aqueducts,
paved roads, and public bathhouses throughout the empire.
""")

page_count = len(doc)
doc.save(pdf_path)
doc.close()
print(f"Created multi-page test PDF with {page_count} pages at: {pdf_path}")
