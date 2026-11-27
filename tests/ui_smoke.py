"""Headless UI smoke test: exercises every tab with the sample dataset."""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("../app.py", default_timeout=120).run()
assert not at.exception, at.exception
at.button[0].click().run()  # Load sample
assert not at.exception, at.exception
print("loaded; tabs:", len(at.tabs), "metrics:", len(at.metric))
btn = [b for b in at.button if "Auto-Clean" in b.label][0]
btn.click().run()
assert not at.exception, at.exception
print("after clean metrics:", [(m.label, m.value) for m in at.metric][:12])
at.run()
# granular form submit
sub = [b for b in at.button if "Apply Selected" in b.label][0]
sub.click().run()
assert not at.exception, at.exception
reset = [b for b in at.button if "Reset" in b.label][0]
reset.click().run()
assert not at.exception, at.exception
print("OK, no exceptions; errors:", len(at.error), "warnings:", len(at.warning))
