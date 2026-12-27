
from database.connection import get_db_connection

try:
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT current_database(), version();"
            )

            result = cursor.fetchone()

            print("Successfully connected to PostgreSQL!")
            print("Database:", result[0])
            print("PostgreSQL:", result[1])

except Exception as error:
    print("Database connection failed!")
    print(error)
