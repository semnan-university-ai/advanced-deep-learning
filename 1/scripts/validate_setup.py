import importlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MODULES = {
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
    "opencv-python-headless": "cv2",
    "clean-fid": "cleanfid.fid",
    "python-docx": "docx",
    **{name: name for name in """
        numpy scipy pandas matplotlib seaborn jupyterlab tqdm rich tensorboard psutil
        torch torchvision torchaudio torchmetrics transformers datasets accelerate
        diffusers peft bitsandbytes safetensors evaluate shap lime captum lpips gymnasium
    """.split()},
}


def main():
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Activate the project Python 3.11 environment.")
    failed = []
    for package, module in MODULES.items():
        try:
            importlib.import_module(module)
            print(
                json.dumps(
                    {
                        "package": package,
                        "version": importlib.metadata.version(package),
                        "check": "passed",
                    }
                ),
                flush=True,
            )
        except Exception as error:
            failed.append(package)
            print(
                json.dumps(
                    {"package": package, "check": "failed", "error": str(error)}
                ),
                flush=True,
            )

    if "python-docx" not in failed:
        from docx import Document

        sentence = "Phase 0 document generation test"
        with tempfile.TemporaryDirectory(prefix="document-check-") as temporary:
            directory = Path(temporary)
            docx = directory / "test.docx"
            document = Document()
            document.add_paragraph(sentence)
            document.save(docx)
            with zipfile.ZipFile(docx) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError("Invalid DOCX ZIP file.")
            if Document(docx).paragraphs[0].text != sentence:
                raise RuntimeError("DOCX text differs from input.")
            subprocess.run(
                [
                    "libreoffice",
                    f"-env:UserInstallation={(directory / 'profile').as_uri()}",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(directory),
                    str(docx),
                ],
                check=True,
                timeout=90,
            )
            pdf_text = subprocess.check_output(
                ["pdftotext", str(directory / "test.pdf"), "-"], text=True, timeout=20
            )
            if sentence not in pdf_text:
                raise RuntimeError("PDF text differs from input.")
        print(json.dumps({"docx_generation": "passed", "pdf_generation": "passed"}))
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
