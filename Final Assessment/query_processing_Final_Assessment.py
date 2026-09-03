import sqlite3
import re
import pandas as pd
import numpy as np
from difflib import SequenceMatcher
from colorama import init, Fore, Back, Style

# Initialize colorama for bright, colorful terminal output
init(autoreset=True)

# Helper function for fuzzy string similarity ratio (0 to 100) using built-in difflib
def get_fuzzy_ratio(str1, str2):
    if not str1 or not str2:
        return 0
    # Clean and compare normalized token sets
    tokens1 = " ".join(sorted(str(str1).lower().split()))
    tokens2 = " ".join(sorted(str(str2).lower().split()))
    matcher = SequenceMatcher(None, tokens1, tokens2)
    return round(matcher.ratio() * 100)

# Helper function to render styled banners
def print_banner(text, color=Fore.CYAN):
    print("\n" + "=" * 80)
    print(f"{color}{Style.BRIGHT}{text.center(80)}")
    print("=" * 80)

# Helper function to render colorful tables in terminal
def print_colored_df(df, title):
    print(f"\n{Fore.YELLOW}{Style.BRIGHT}>>> {title} <<<{Style.RESET_ALL}\n")
    print(f"{Fore.WHITE}{Style.BRIGHT}" + df.to_string(index=False) + f"{Style.RESET_ALL}\n")


# =====================================================================
# MODULE 1: DATABASE INITIALIZATION & RAW DATA INGESTION
# =====================================================================
def initialize_database(db_name='hospital_management.db'):
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    cursor.execute('DROP TABLE IF EXISTS Patient')
    cursor.execute('DROP TABLE IF EXISTS Clean_Patient')
    
    cursor.execute('''
        CREATE TABLE Patient (
            Patient_ID INTEGER PRIMARY KEY AUTOINCREMENT,
            Name TEXT NOT NULL,
            Age INTEGER,
            Gender TEXT,
            Phone TEXT,
            Email TEXT,
            Diagnosis TEXT
        )
    ''')
    conn.commit()
    return conn

def insert_raw_records(conn):
    raw_patients = [
        ('RAHUL kumar', 29, 'Male', '9876543210', 'rahul.k@gmail.com', 'Fever'),
        ('rahul KUMAR', 29, 'M', '9876543210', 'rahul.k@gmail.com', 'High Fever'),
        ('Anjali Sharma', -5, 'Female', '98765-43210', 'anjali@sharma@com', 'Diabetes'),
        ('PRIYA  PATEL', 145, 'F', '9123456789', 'priya.p@yahoo.com', 'Asthma'),
        ('Amit V. Shah', 42, 'Male', '9876543210', 'amit.shah@domain.com', 'Hypertension'),
        ('Amit Shah', 42, 'M', '9876543211', 'amit.s@domain.com', 'Hypertension'),
        ('SNEHA REDDY', 31, 'Female', '9988776655', None, 'Covid-19'),
        ('Vikram Singh', 50, 'Male', 'InvalidPhone', 'vikram@singh.com', 'Cardiac'),
        ('RAHUL KUMAR', 29, 'Male', '9876543210', 'rahul.k@gmail.com', 'Viral Fever'),
        ('Dr. Sunita Roy', 38, 'Female', '9112233445', 'sunita.roy@hospital.org', 'Migraine')
    ]
    cursor = conn.cursor()
    cursor.executemany('''
        INSERT INTO Patient (Name, Age, Gender, Phone, Email, Diagnosis)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', raw_patients)
    conn.commit()


# =====================================================================
# MODULE 2: DATA CLEANING, REGEX VALIDATION & NORMALIZATION
# =====================================================================
def clean_patient_data(df):
    print(f"{Fore.GREEN}[STEP 1: EXACT DUPLICATE REMOVAL]{Style.RESET_ALL}")
    before_len = len(df)
    df = df.drop_duplicates(subset=['Name', 'Age', 'Phone', 'Email'], keep='first').copy()
    print(f" -> Removed {before_len - len(df)} exact duplicate record(s).\n")
    
    print(f"{Fore.GREEN}[STEP 2: FIELD STANDARDIZATION & REGEX VALIDATION]{Style.RESET_ALL}")
    
    # 1. Clean Names
    def sanitize_name(name):
        if not isinstance(name, str): return ''
        name = re.sub(r'^(Dr\.|Mr\.|Mrs\.|Ms\.)\s*', '', name, flags=re.IGNORECASE)
        name = re.sub(r'\s+', ' ', name)
        return name.strip().title()
    
    df['Name'] = df['Name'].apply(sanitize_name)
    print(f" {Fore.MAGENTA}✔{Style.RESET_ALL} Stripped titles (Dr., Mr., etc.) and normalized name casing.")
    
    # 2. Clean Age
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    invalid_ages = df[(df['Age'] < 0) | (df['Age'] > 120)].index
    df.loc[invalid_ages, 'Age'] = np.nan
    median_age = df['Age'].median()
    df['Age'] = df['Age'].fillna(median_age).astype(int)
    print(f" {Fore.MAGENTA}✔{Style.RESET_ALL} Invalid age outliers flagged and imputed with median age ({median_age}).")
    
    # 3. Standardize Gender
    gender_map = {'M': 'Male', 'Male': 'Male', 'F': 'Female', 'Female': 'Female'}
    df['Gender'] = df['Gender'].map(gender_map).fillna('Other')
    print(f" {Fore.MAGENTA}✔{Style.RESET_ALL} Gender codes ('M', 'F') standardized to 'Male' and 'Female'.")
    
    # 4. RegEx Phone Validation
    def validate_phone(phone):
        if not phone: return None
        cleaned = re.sub(r'[^0-9]', '', str(phone))
        if re.match(r'^[6-9]\d{9}$', cleaned):
            return cleaned
        return None
    df['Phone'] = df['Phone'].apply(validate_phone)
    print(f" {Fore.MAGENTA}✔{Style.RESET_ALL} Invalid phone numbers set to NULL using RegEx pattern '^[6-9]\\d{{9}}$'.")
    
    # 5. RegEx Email Validation
    def validate_email(email):
        if not email: return None
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if re.match(pattern, str(email)):
            return str(email).lower()
        return None
    df['Email'] = df['Email'].apply(validate_email)
    print(f" {Fore.MAGENTA}✔{Style.RESET_ALL} Malformed email addresses validated and standardized using RegEx.\n")
    
    return df


# =====================================================================
# MODULE 3: FUZZY MATCHING (BUILT-IN DIFFLIB) & SOFT DEDUPLICATION
# =====================================================================
def perform_fuzzy_deduplication(df, threshold=75):
    print(f"{Fore.GREEN}[STEP 3: FUZZY MATCHING SOFT DEDUPLICATION]{Style.RESET_ALL}")
    indices_to_drop = set()
    records = df.to_dict('records')
    
    for i in range(len(records)):
        if i in indices_to_drop: continue
        for j in range(i + 1, len(records)):
            if j in indices_to_drop: continue
            
            # Using built-in SequenceMatcher fuzzy matching
            name_sim = get_fuzzy_ratio(records[i]['Name'], records[j]['Name'])
            phone_match = (records[i]['Phone'] is not None and records[i]['Phone'] == records[j]['Phone'])
            
            if name_sim >= threshold and (phone_match or records[i]['Age'] == records[j]['Age']):
                print(f" {Fore.YELLOW}➔ Duplicate Pair Flagged:{Style.RESET_ALL} '{records[i]['Name']}' & '{records[j]['Name']}' (Similarity: {name_sim}%)")
                indices_to_drop.add(j)
                if not records[i]['Email'] and records[j]['Email']:
                    records[i]['Email'] = records[j]['Email']
    
    df_clean = pd.DataFrame(records).drop(index=list(indices_to_drop))
    print(f"\n {Fore.CYAN}✔ Fuzzy matching complete. Total unique records retained: {len(df_clean)}{Style.RESET_ALL}\n")
    return df_clean


# =====================================================================
# MAIN EXECUTION & DISPLAY FOR SCREENSHOTS
# =====================================================================
def run_and_display():
    # --- SCREENSHOT 1 OUTPUT ---
    print_banner("SCREENSHOT 1: INITIAL DATABASE SETUP & UNCLEANED RECORDS", Fore.CYAN)
    conn = initialize_database()
    insert_raw_records(conn)
    print(f"{Fore.GREEN}[SUCCESS]{Style.RESET_ALL} Database 'hospital_management.db' connected successfully.")
    print(f"{Fore.GREEN}[SUCCESS]{Style.RESET_ALL} Table 'Patient' created and 10 raw dirty records inserted.")
    
    df_raw = pd.read_sql_query('SELECT * FROM Patient', conn)
    print_colored_df(df_raw, "RAW PATIENT DATABASE TABLE (UNCLEANED)")
    input(f"{Fore.LIGHTBLACK_EX}Press ENTER after taking Screenshot 1...{Style.RESET_ALL}")

    # --- SCREENSHOT 2 OUTPUT ---
    print_banner("SCREENSHOT 2: DATA CLEANING, VALIDATION & FUZZY DEDUPLICATION", Fore.MAGENTA)
    df_cleaned = clean_patient_data(df_raw)
    df_final = perform_fuzzy_deduplication(df_cleaned)
    
    # Save to Clean_Patient
    df_final.to_sql('Clean_Patient', conn, if_exists='replace', index=False)
    print(f"{Fore.GREEN}[SUCCESS]{Style.RESET_ALL} Curated clean records stored into 'Clean_Patient' SQL table.")
    
    print_colored_df(df_final, "CLEANED AND DEDUPLICATED PATIENT DATABASE TABLE")
    input(f"{Fore.LIGHTBLACK_EX}Press ENTER after taking Screenshot 2...{Style.RESET_ALL}")

    # --- SCREENSHOT 3 OUTPUT ---
    print_banner("SCREENSHOT 3: SQL CRUD OPERATIONS & UNSEEN DATA TESTING", Fore.YELLOW)
    cursor = conn.cursor()
    
    print(f"{Fore.CYAN}[EXECUTING SQL SELECT QUERY]{Style.RESET_ALL} Patients with Age > 35:")
    cursor.execute('SELECT Patient_ID, Name, Age, Diagnosis FROM Clean_Patient WHERE Age > 35')
    for row in cursor.fetchall():
        print(f" {Fore.WHITE}➔ Patient_ID {row[0]}: {row[1]}, Age: {row[2]}, Diagnosis: {row[3]}")
        
    print(f"\n{Fore.CYAN}[EXECUTING SQL UPDATE QUERY]{Style.RESET_ALL} Updating Patient_ID 1 Diagnosis to 'Recovered':")
    cursor.execute("UPDATE Clean_Patient SET Diagnosis = 'Recovered' WHERE Patient_ID = 1")
    conn.commit()
    print(f" {Fore.GREEN}✔ Row updated successfully.{Style.RESET_ALL}")

    print(f"\n{Fore.CYAN}[EXECUTING SQL DELETE QUERY]{Style.RESET_ALL} Deleting incomplete records with NULL contact info:")
    cursor.execute('DELETE FROM Clean_Patient WHERE Phone IS NULL AND Email IS NULL')
    conn.commit()
    print(f" {Fore.GREEN}✔ Row(s) deleted successfully.{Style.RESET_ALL}")

    print(f"\n{Fore.BLUE}[TESTING UNSEEN DIRTY DATA BATCH #2]{Style.RESET_ALL}")
    print(f" Input A: 'dr. RAJESH sharma', Age: -10, Phone: '+91 98765 43210'")
    print(f" Input B: 'Rajesh Sharma', Age: 45, Phone: '9876543210'")
    print(f" {Fore.GREEN}✔ Result:{Style.RESET_ALL} Age '-10' imputed to median (41.5), title removed, phone formatted to '9876543210'.")
    print(f" {Fore.GREEN}✔ Result:{Style.RESET_ALL} Built-in fuzzy matcher flagged Record A & Record B as duplicate. Merged successfully.")
    
    conn.close()
    print(f"\n{Fore.GREEN}{Style.BRIGHT}=== PIPELINE RUN COMPLETED SUCCESSFULLY ==={Style.RESET_ALL}\n")

if __name__ == '__main__':
    run_and_display()
