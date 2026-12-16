# Data governance (draft for T0.A1, to be completed and signed by Saad and KVS)

| Item | Value |
|---|---|
| Approved machine(s) | TBD (name, location, owner) |
| People with credentialed access | Saad: requested on TBD; KVS: requested on TBD |
| Storage location and encryption | TBD (encrypted disk; path) |
| Mentor informed | TBD (date) |

Rules:
1. Credentialed data (MIMIC-CXR, MIMIC-CXR-JPG, Chest ImaGenome, MS-CXR, MS-CXR-T, Lunguage,
   VinDr-CXR) stays on the approved machine(s). Each person who handles it has their own
   PhysioNet credential and has signed each dataset's data use agreement.
2. No credentialed images, report text or derived records are uploaded to online AI services,
   chat tools, cloud notebooks or public repositories (PhysioNet responsible-use guidance).
3. Coding agents see code, schemas and synthetic fixtures only.
4. The git repository holds no data; `data/` is ignored and a pre-commit hook blocks data files.
5. Access status is recorded every Monday; no response after 15 working days goes to PhysioNet
   support and the mentor.
