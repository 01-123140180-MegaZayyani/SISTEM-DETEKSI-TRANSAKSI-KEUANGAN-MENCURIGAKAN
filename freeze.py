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


# 2. Daftarkan halaman yang ingin dirender.
# Akhiran '/' membuat hasilnya berupa folder berisi index.html
@freezer.register_generator
def url_generator():
    yield '/'
    yield '/upload/'
    yield '/about/'

    # Halaman detail untuk setiap hasil analisis
    analyses_dir = os.path.join(app.root_path, 'instance', 'analyses')
    if os.path.isdir(analyses_dir):
        for fname in os.listdir(analyses_dir):
            if fname.endswith('.csv'):
                analysis_id = os.path.splitext(fname)[0]
                yield f'/result/{analysis_id}/'


if __name__ == '__main__':
    # Bersihkan hasil build lama agar tidak bentrok antara file dan folder
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    freezer.freeze()
    print(f'Selesai. Hasil ada di {BUILD_DIR}')
