from flask import Flask, render_template, request, redirect, url_for, send_file
import pandas as pd
from datetime import datetime
import os
import joblib
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from io import BytesIO

from model import train_model, TaxFraudDetector

app = Flask(__name__, template_folder='app/templates', static_folder='app/static')

MODEL_PATH = "models/tax_fraud_detector.joblib"
DATA_PATH = "smoted_tax_filing_dataset.csv"

# Load model on startup
if not os.path.exists(MODEL_PATH):
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Training data missing at {DATA_PATH}")
    train_model(DATA_PATH, MODEL_PATH)

detector: TaxFraudDetector = TaxFraudDetector.load_model(MODEL_PATH)
encoders = detector.encoders

if encoders is None:
    raise RuntimeError("Model encoders not found. Retrain the model.")

# Utility functions

def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default


def is_valid_pan(pan):
    """Validate PAN card number format: 5 letters + 4 digits + 1 letter"""
    import re
    return bool(re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan))


def tax_slab_estimate(total_income):
    tax = 0.0
    income = max(0.0, total_income)

    slabs = [
        (250000, 0.0),
        (500000, 0.05),
        (1000000, 0.20),
        (float('inf'), 0.30)
    ]

    prev = 0
    remaining = income

    for bound, rate in slabs:
        taxable = max(0, min(remaining, bound - prev))
        tax += taxable * rate
        remaining -= taxable
        prev = bound
        if remaining <= 0:
            break

    return tax


# detailed summary generator 

def generate_elaborate_summary(df, prediction, confidence):
    row = df.iloc[0]
    issues = []
    recommendations = []
    details = {}

    # 1. Income structure check
    comp_sum = (
        row["Income_from_Salary"] +
        row["Income_from_House_Property"] +
        row["Income_from_Other_Sources"]
    )
    comp_diff = row["Total_Income"] - comp_sum

    details["Component_Sum"] = {
        "reported_total": float(row["Total_Income"]),
        "component_sum": float(comp_sum),
        "difference": float(comp_diff)
    }

    if abs(comp_diff) > max(0.01 * row["Total_Income"], 1000):
        issues.append("Total income does not match sum of income components.")
        recommendations.append(
            f"Difference of ₹{comp_diff:,.2f}. Recheck salary, house property, and other income entries."
        )

    # 2. Refund vs tax
    if row["Refund_Claimed"] > row["Tax_Paid"]:
        issues.append("Refund claimed is higher than tax paid.")
        recommendations.append("Verify refund claim and TDS credit entries.")

    # 3. Deduction ratio
    if row["Deduction_Ratio"] > 0.5:
        issues.append("Deduction ratio exceeds 50% of total income.")
        recommendations.append("Review and validate 80C and 80D deduction proofs.")

    # 4. Tax estimation comparison
    slab_est = tax_slab_estimate(row["Total_Income"])
    tax_shortfall = slab_est - row["Tax_Paid"]

    if tax_shortfall > 2000:
        issues.append(f"Possible tax underpayment approx ₹{tax_shortfall:,.2f}.")
        recommendations.append("Review missing TDS or incorrect taxable income calculations.")

    # 5. Filing date issues
    if row["Days_Since_Filing"] < 0:
        issues.append("Filing date is in the future.")
        recommendations.append("Correct the filing date.")

  
    # 6. Always add model verdict
    issues.append(f"Model verdict: {prediction} (Confidence: {confidence:.2%})")
    # recommendations.append("Review above points as applicable.")

    explanation = []

    # Income explanation
    if abs(comp_diff) < 1000:
        explanation.append(
            f"The reported total income of ₹{row['Total_Income']:,.2f} closely matches "
            f"the sum of salary, house property, and other income components (₹{comp_sum:,.2f}). "
            f"This suggests that the income disclosure is consistent and accurate."
        )
    else:
        explanation.append(
            f"There is a discrepancy of ₹{comp_diff:,.2f} between your reported total income "
            f"and the sum of all income sources. This may indicate missing or incorrect entries."
        )

    # Deduction explanation
    if row["Deduction_Ratio"] < 0.5:
        explanation.append(
            f"Your total deductions constitute {row['Deduction_Ratio'] * 100:.1f}% of your income, "
            f"which falls within the expected range for most taxpayers."
        )
    else:
        explanation.append(
            f"Your deductions make up {row['Deduction_Ratio'] * 100:.1f}% of your income, "
            f"which is unusually high and may require supporting documentation."
        )

    # Tax liability explanation
    if abs(tax_shortfall) < 2000:
        explanation.append(
            f"The tax paid (₹{row['Tax_Paid']:,.2f}) aligns closely with the estimated slab-based liability "
            f"(₹{slab_est:,.2f}). This indicates proper and compliant tax computation."
        )
    else:
        explanation.append(
            f"There appears to be a significant tax shortfall of approximately ₹{tax_shortfall:,.2f} "
            f"when compared to the expected slab tax (₹{slab_est:,.2f})."
        )

    # Model verdict explanation
    if prediction.lower() == "valid":
        explanation.append(
            f"Based on the consistency between income, deductions, tax payments, "
            f"and other parameters, the system classifies this filing as **Valid** with a high confidence of {confidence:.0%}. "
            f"No major red flags were detected."
        )
    else:
        explanation.append(
            f"Due to detected inconsistencies, the filing has been flagged as **{prediction}**. "
            f"The model is {confidence:.0%} confident that a review is needed."
        )

    final_explanation = "\n\n".join(explanation)

    return {
        "Detected Issues": issues,
        "Recommendation": recommendations,
        "": final_explanation,
        # "Details": details
    }

def generate_pdf_report(prediction, confidence, summary, now):
    """Generate a PDF report for the tax fraud analysis."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=30,
        alignment=1  # Center alignment
    )

    heading_style = ParagraphStyle(
        'Heading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=15,
        textColor=colors.darkblue
    )

    normal_style = styles['Normal']
    normal_style.spaceAfter = 10

    # Content elements
    elements = []

    # Title
    elements.append(Paragraph("Tax Fraud Detection Report", title_style))
    elements.append(Spacer(1, 12))

    # Report generation date
    elements.append(Paragraph(f"Report Generated: {now.strftime('%B %d, %Y at %I:%M %p')}", normal_style))
    elements.append(Spacer(1, 20))

    # Risk Assessment
    elements.append(Paragraph("Risk Assessment", heading_style))

    risk_level = "High Risk" if prediction == "Fraudulent" else "Medium Risk" if prediction == "Suspicious" else "Low Risk"
    risk_color = colors.red if prediction == "Fraudulent" else colors.orange if prediction == "Suspicious" else colors.green

    risk_data = [
        ["Risk Level", risk_level],
        ["Confidence", f"{confidence * 100:.1f}%" if confidence else "N/A"],
        ["Analysis Date", now.strftime('%B %d, %Y')]
    ]

    risk_table = Table(risk_data, colWidths=[120, 200])
    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BACKGROUND', (1, 0), (1, 0), risk_color),
        ('TEXTCOLOR', (1, 0), (1, 0), colors.white),
    ]))
    elements.append(risk_table)
    elements.append(Spacer(1, 20))

    # Summary
    if summary:
        elements.append(Paragraph("Analysis Summary", heading_style))

        if "Human_Readable" in summary:
            elements.append(Paragraph(summary["Human_Readable"], normal_style))
            elements.append(Spacer(1, 15))

        # Detected Issues
        if "Detected Issues" in summary and summary["Detected Issues"]:
            elements.append(Paragraph("Detected Issues", heading_style))
            for issue in summary["Detected Issues"]:
                elements.append(Paragraph(f"• {issue}", normal_style))
            elements.append(Spacer(1, 15))

        # Recommendations
        if "Recommendation" in summary and summary["Recommendation"]:
            elements.append(Paragraph("Recommendations", heading_style))
            for rec in summary["Recommendation"]:
                elements.append(Paragraph(f"• {rec}", normal_style))
            elements.append(Spacer(1, 15))

        # Details
        if "Details" in summary and summary["Details"]:
            elements.append(Paragraph("Detailed Analysis", heading_style))
            for section, content in summary["Details"].items():
                elements.append(Paragraph(section.replace("_", " ").title(), styles['Heading3']))
                if isinstance(content, dict):
                    detail_data = [[k.replace("_", " ").title(), str(v)] for k, v in content.items()]
                    detail_table = Table(detail_data, colWidths=[150, 150])
                    detail_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, -1), 9),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ]))
                    elements.append(detail_table)
                    elements.append(Spacer(1, 10))
                else:
                    elements.append(Paragraph(str(content), normal_style))

    # Footer
    elements.append(Spacer(1, 30))
    elements.append(Paragraph("This report was generated by TaxShield AI Tax Fraud Detection System", styles['Italic']))
    elements.append(Paragraph("For official use only. Please consult with a tax professional for detailed advice.", styles['Italic']))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer

# Routes

@app.route("/")
def home():
    states = list(encoders["State"].classes_)
    return render_template("index.html", states=states)


@app.route("/results", methods=["POST"])
def results():
    try:
        data = request.form.to_dict()

        # Validate PAN card number
        pan_number = data.get("pan_number", "").strip().upper()
        if not is_valid_pan(pan_number):
            return render_template(
                "results.html",
                error="Invalid PAN Card Number. Please enter a valid PAN in the format ABCDE1234F (5 letters + 4 digits + 1 letter).",
                summary=None,
                prediction=None,
                confidence=None,
                now=datetime.now()
            )

        input_dict = {
            "Total_Income": safe_float(data.get("total_income")),
            "Income_from_Salary": safe_float(data.get("income_salary")),
            "Income_from_House_Property": safe_float(data.get("income_house")),
            "Income_from_Other_Sources": safe_float(data.get("income_other")),
            "Deductions_80C": safe_float(data.get("deduction_80c")),
            "Deductions_80D": safe_float(data.get("deduction_80d")),
            "Tax_Paid": safe_float(data.get("tax_paid")),
            "Refund_Claimed": safe_float(data.get("refund_claimed")),
            "Filing_Status": data.get("filing_status"),
            "State": data.get("state"),
            "Filing_Date": data.get("filing_date")
        }

        df = pd.DataFrame([input_dict])

        try:
            df["Filing_Date"] = pd.to_datetime(df["Filing_Date"])
        except:
            df["Filing_Date"] = pd.Timestamp.now()

        df["Days_Since_Filing"] = (pd.Timestamp.now() - df["Filing_Date"]).dt.days.clip(lower=0)

        df["Deduction_Ratio"] = (df["Deductions_80C"] + df["Deductions_80D"]) / (df["Total_Income"] + 1e-6)
        df["Tax_Ratio"] = df["Tax_Paid"] / (df["Total_Income"] + 1e-6)

        prediction, confidence = detector.predict(df)
        summary = generate_elaborate_summary(df, prediction, confidence)

        return render_template(
            "results.html",
            prediction=prediction,
            confidence=confidence,
            summary=summary,
            error=None,
            now=datetime.now()
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template(
            "results.html",
            error=str(e),
            summary=None,
            prediction=None,
            confidence=None,
            now=datetime.now()
        )


@app.route("/download_pdf", methods=["POST"])
def download_pdf():
    try:
        data = request.form.to_dict()

        # Validate PAN card number
        pan_number = data.get("pan_number", "").strip().upper()
        # if not is_valid_pan(pan_number):
        #    return f"Error: Invalid PAN Card Number. Please enter a valid PAN in the format ABCDE1234F (5 letters + 4 digits + 1 letter).", 400

        input_dict = {
            "Total_Income": safe_float(data.get("total_income")),
            "Income_from_Salary": safe_float(data.get("income_salary")),
            "Income_from_House_Property": safe_float(data.get("income_house")),
            "Income_from_Other_Sources": safe_float(data.get("income_other")),
            "Deductions_80C": safe_float(data.get("deduction_80c")),
            "Deductions_80D": safe_float(data.get("deduction_80d")),
            "Tax_Paid": safe_float(data.get("tax_paid")),
            "Refund_Claimed": safe_float(data.get("refund_claimed")),
            "Filing_Status": data.get("filing_status"),
            "State": data.get("state"),
            "Filing_Date": data.get("filing_date")
        }

        df = pd.DataFrame([input_dict])

        try:
            df["Filing_Date"] = pd.to_datetime(df["Filing_Date"])
        except:
            df["Filing_Date"] = pd.Timestamp.now()

        df["Days_Since_Filing"] = (pd.Timestamp.now() - df["Filing_Date"]).dt.days.clip(lower=0)
        df["Deduction_Ratio"] = (df["Deductions_80C"] + df["Deductions_80D"]) / (df["Total_Income"] + 1e-6)
        df["Tax_Ratio"] = df["Tax_Paid"] / (df["Total_Income"] + 1e-6)

        prediction, confidence = detector.predict(df)
        summary = generate_elaborate_summary(df, prediction, confidence)

        # Generate PDF
        pdf_buffer = generate_pdf_report(prediction, confidence, summary, datetime.now())

        # Return PDF as downloadable file
        return send_file(
            pdf_buffer,
            as_attachment=True,
            download_name=f"tax_fraud_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mimetype='application/pdf'
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error generating PDF: {str(e)}", 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
