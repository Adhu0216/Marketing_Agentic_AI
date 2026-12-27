
import os

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

from langgraph.checkpoint.postgres import PostgresSaver


load_dotenv()


def create_postgres_checkpointer():
    """
    Create a PostgreSQL-backed LangGraph checkpointer.

    Returns:
        tuple:
            - PostgresSaver instance
            - Active PostgreSQL connection

    The connection must remain open while the graph is being used.
    """

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is not configured in the .env file."
        )

    connection = psycopg.connect(
        database_url,
        autocommit=True,
        row_factory=dict_row
    )

    try:
        checkpointer = PostgresSaver(connection)

        # Create checkpoint tables if they do not already exist.
        checkpointer.setup()

        print("[SUCCESS] PostgreSQL checkpointer initialized.")

        return checkpointer, connection

    except Exception:
        connection.close()
        raise
