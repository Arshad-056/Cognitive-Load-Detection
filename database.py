import sqlite3
import pandas as pd
from datetime import datetime

class DatabaseHandler:
    def __init__(self, db_name="cognitive_data.db"):
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self.create_table()

    def create_table(self):
        query = """
        CREATE TABLE IF NOT EXISTS session_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            timestamp DATETIME,
            cognitive_load INTEGER,
            status TEXT,
            distracted BOOLEAN
        )
        """
        self.conn.execute(query)
        self.conn.commit()

    def log_data(self, session_id, load_score, status, distracted):
        query = """
        INSERT INTO session_logs (session_id, timestamp, cognitive_load, status, distracted)
        VALUES (?, ?, ?, ?, ?)
        """
        self.conn.execute(query, (session_id, datetime.now(), load_score, status, distracted))
        self.conn.commit()

    def get_session_data(self, session_id):
        # Return data as a Pandas DataFrame for easy graphing in Streamlit
        query = f"SELECT timestamp, cognitive_load, status, distracted FROM session_logs WHERE session_id = '{session_id}'"
        return pd.read_sql_query(query, self.conn)