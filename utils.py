import pandas as pd

def detect_suspicious_ip(df):

    ip_counts = df["ip_address"].value_counts()

    suspicious_ips = ip_counts[ip_counts > 1]

    return suspicious_ips