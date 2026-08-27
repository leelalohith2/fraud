from __future__ import annotations

from pathlib import Path
import pandas as pd


def export_excel(df, customers, merchants, path):
    path = Path(path)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Transactions")
        customers.to_excel(writer, index=False, sheet_name="Customers")
        merchants.to_excel(writer, index=False, sheet_name="Merchants")
    return str(path)


def export_pdf(df, customers, merchants, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    path = Path(path)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    story = [
        Paragraph("Fraud Intelligence Command Center", styles["Title"]),
        Spacer(1, 12),
        Paragraph(
            f"Transactions: {len(df):,} | Fraud-labelled: {int(df['is_fraud'].sum()):,} | "
            f"Average risk: {float(df['hybrid_score'].mean()):.1f}/100",
            styles["BodyText"],
        ),
        Spacer(1, 14),
        Paragraph("Top Customers by Risk", styles["Heading2"]),
    ]
    sample = customers.head(10)[["customer_id", "risk_score", "total_fraud", "total_transactions"]].copy()
    data = [list(sample.columns)] + sample.round(2).astype(str).values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.extend([table, Spacer(1, 14), Paragraph("Top Merchants by Fraud Rate", styles["Heading2"])])
    sample2 = merchants.head(10)[["merchant", "fraud_rate", "fraud", "total_transactions"]].copy()
    data2 = [list(sample2.columns)] + sample2.round(2).astype(str).values.tolist()
    table2 = Table(data2, repeatRows=1)
    table2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(table2)
    doc.build(story)
    return str(path)
