# SmartSpend AI

A personal budget tracker that reads receipts, forecasts spending and flags unusual transactions. Built with Python, Streamlit, Firebase and scikit-learn as my BCA major project.

<!-- Add 3-4 screenshots here, for example:
![Overview](screenshots/overview.png)
-->

## Features

- **Receipt scanning:** upload a photo, and Tesseract OCR extracts the total and matches known vendors. You check the details before saving.
- **Forecasting:** linear regression on monthly totals estimates future income and expenses.
- **Unusual spending alerts:** an Isolation Forest model highlights transactions with unusual amounts.
- **Budget advice:** simple rules based on the 50/30/20 guideline, your budget and your savings goal.
- **Dashboard:** interactive Plotly charts for income, expenses and categories.
- **Transaction history:** add, search, filter and delete transactions, and download a PDF report.
- **Accounts:** email and password sign-up, with each user's transactions stored in Cloud Firestore.
- **Indian formatting:** amounts shown in rupees with lakh-style commas.

## Tech stack

| Area | Tools |
|---|---|
| App | Python, Streamlit |
| Data | pandas, NumPy |
| Machine learning | scikit-learn |
| OCR | Tesseract, pytesseract, Pillow |
| Charts and reports | Plotly, fpdf2 |
| Backend | Firebase Authentication, Cloud Firestore |

## Run it locally

You need Python 3.11, [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and a Firebase project.

1. Clone the repository and install the packages:

   ```bash
   git clone https://github.com/Skywalker-dev-sudo/smart-spend-ai.git
   cd smart-spend-ai
   pip install -r requirements.txt
   ```

2. Install Tesseract. On Windows, the app expects it at `C:\Program Files\Tesseract-OCR\tesseract.exe`. On Debian or Ubuntu, run:

   ```bash
   sudo apt install tesseract-ocr
   ```

3. In the Firebase Console, enable **Email/Password** sign-in and create a **Firestore** database.

4. Download a service account key from **Project settings > Service accounts**. Save it in the project folder as `serviceAccountKey.json`. **Never commit this file.** On Streamlit Cloud, put the same values under `[firebase]` in the app's secrets instead.

5. Start the app:

   ```bash
   streamlit run app.py
   ```

To try it without real data, create an account and choose **Developer Tools > Generate 90-Day Demo Data** in the sidebar.

## Project structure

```text
app.py             Main app: interface, Firebase, OCR and machine learning
ai_engine.py       Earlier standalone version of the ML code
inr_utils.py       Rupee formatting helpers
requirements.txt   Python packages
packages.txt       System packages for Streamlit Cloud
```

## Limitations

- Bank sync and the Pro upgrade are simulations. No real bank or payment service is connected.
- Forecasts need at least two months of data and are simple estimates, not financial advice.
- OCR accuracy depends on the quality of the receipt photo.

## Author

**Dhiraj Balchandani**, Flutter and full-stack developer: [GitHub](https://github.com/Skywalker-dev-sudo) · [LinkedIn](https://www.linkedin.com/in/dhiraj-balchandani-935b58270/)
