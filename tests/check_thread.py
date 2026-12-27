"""Show the saved state for a thread. Usage: python check_thread.py <thread_id>"""
import sys

from main import get_workflow_config, initialize_application

thread_id = sys.argv[1]
graph = initialize_application()["graph"]
config = get_workflow_config(thread_id)

snapshot = graph.get_state(config)
print("\nNext node(s):", snapshot.next)
print("Checkpoints saved:", len(list(graph.get_state_history(config))))
print("\nSaved state values:")
for key, value in snapshot.values.items():
    text = str(value)
    print(f"- {key}: {text[:100].replace(chr(10), ' ')}{'...' if len(text) > 100 else ''}")
