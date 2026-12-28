"""The smoke test ships in the package since the version after 0.7.0 (ADR-0045). The page of the versions up to 0.7.0 on PyPI sends the reader to
this address, so it says where the script is now."""
import sys

sys.exit('The smoke test is now at https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/hw_ai_probe/smoke.py (python smoke.py, any version).\n'
         'After 0.7.0 it comes with the library: hw-ai-probe run smoke-test')
