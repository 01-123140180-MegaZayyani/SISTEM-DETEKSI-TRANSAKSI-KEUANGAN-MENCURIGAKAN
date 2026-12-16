import os
import shutil
import warnings
from pathlib import Path

from flask_frozen import Freezer, MimetypeMismatchWarning

from app import app

# 1. Konfigurasi Frozen-Flask untuk GitHub Pages
BUILD_DIR = os.path.join(app.root_path, '_site')

app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = BUILD_DIR
app.config['FREEZER_DEFAULT_MIMETYPE'] = 'text/html'

warnings.filterwarnings('ignore', category=MimetypeMismatchWarning)

# log_url_for=False: URL dari url_for() di template tidak ikut dirender,
# sehingga route /delete dan /download tidak ikut dipanggil saat proses freeze
freezer = Freezer(app, log_url_for=False)


# 2. Daftarkan halaman dan aset hasil evaluasi yang ingin dirender
@freezer.register_generator
def url_generator():
    with app.test_client() as client:
        for url in ['/', '/upload', '/about', '/template.csv']:
            if client.get(url).status_code == 200:
                yield url

        # Gambar grafik ROC, Precision-Recall, dll. dari folder results/
        results_dir = Path(app.config['RESULTS_DIR'])
        if results_dir.is_dir():
            for img_path in results_dir.rglob('*'):
                if img_path.is_file() and img_path.suffix.lower() == '.png':
                    rel_path = img_path.relative_to(results_dir).as_posix()
                    yield f'/results/{rel_path}'

        # Halaman detail untuk setiap hasil analisis yang valid di database
        analyses_dir = Path(app.config['DATA_DIR']) / 'analyses'
        if analyses_dir.is_dir():
            for csv_path in analyses_dir.glob('*.csv'):
                url = f'/result/{csv_path.stem}'
                if client.get(url).status_code == 200:
                    yield url


def add_html_extension(build_dir: str) -> None:
    """Beri ekstensi .html pada file route tanpa ekstensi agar dirender browser di GitHub Pages."""
    root = Path(build_dir)
    for name in ['upload', 'about']:
        target = root / name
        if target.is_file():
            target.rename(target.with_suffix('.html'))

    result_dir = root / 'result'
    if result_dir.is_dir():
        for item in result_dir.iterdir():
            if item.is_file() and not item.suffix:
                item.rename(item.with_suffix('.html'))


if __name__ == '__main__':
    # Bersihkan hasil build lama agar tidak bentrok antara file dan folder
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    freezer.freeze()
    add_html_extension(BUILD_DIR)
    print(f'Selesai. Hasil ada di {BUILD_DIR}')