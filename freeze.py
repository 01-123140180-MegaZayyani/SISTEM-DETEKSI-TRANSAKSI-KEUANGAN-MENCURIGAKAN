import os
import shutil
import warnings

from flask_frozen import Freezer, MimetypeMismatchWarning

from app import app

# 1. Konfigurasi Frozen-Flask untuk GitHub Pages
BUILD_DIR = os.path.join(app.root_path, '_site')

app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = BUILD_DIR
app.config['FREEZER_DEFAULT_MIMETYPE'] = 'text/html'

warnings.filterwarnings('ignore', category=MimetypeMismatchWarning)

# log_url_for=False: URL dari url_for() di template tidak ikut dirender,
# sehingga route /delete tidak pernah dipanggil saat proses freeze
freezer = Freezer(app, log_url_for=False)


def _first_valid_url(client, candidates):
    """Kembalikan URL pertama yang merespons HTTP 200, atau None jika tidak ada."""
    for url in candidates:
        resp = client.get(url)
        if resp.status_code == 200:
            return url
    return None


# 2. Daftarkan halaman yang ingin dirender.
# Akhiran '/' diprioritaskan agar hasilnya berupa folder berisi index.html
@freezer.register_generator
def url_generator():
    with app.test_client() as client:
        static_candidates = [
            ['/'],
            ['/upload/', '/upload'],
            ['/about/', '/about'],
        ]
        for candidates in static_candidates:
            valid_url = _first_valid_url(client, candidates)
            if valid_url:
                yield valid_url
            else:
                print(f'Lewati route (tidak ditemukan / bukan 200): {candidates[0]}')

        # Halaman detail untuk setiap hasil analisis
        analyses_dir = os.path.join(app.root_path, 'instance', 'analyses')
        if os.path.isdir(analyses_dir):
            for fname in os.listdir(analyses_dir):
                if fname.endswith('.csv'):
                    analysis_id = os.path.splitext(fname)[0]
                    valid_url = _first_valid_url(
                        client,
                        [f'/result/{analysis_id}/', f'/result/{analysis_id}'],
                    )
                    if valid_url:
                        yield valid_url
                    else:
                        print(f'Lewati hasil analisis (tidak ditemukan): {analysis_id}')


if __name__ == '__main__':
    # Bersihkan hasil build lama agar tidak bentrok antara file dan folder
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    freezer.freeze()
    print(f'Selesai. Hasil ada di {BUILD_DIR}')