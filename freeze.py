import warnings
from flask_frozen import Freezer, MimetypeMismatchWarning
from app import app

# 1. Konfigurasi Frozen-Flask untuk GitHub Pages
app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = '_site'
# Mengubah URL seperti /upload menjadi /upload/index.html agar terbaca sebagai halaman HTML di GitHub Pages
app.config['FREEZER_DEFAULT_MIMETYPE'] = 'text/html'

# Abaikan warning ekstensi file yang wajar terjadi pada URL Flask tanpa .html
warnings.filterwarnings("ignore", category=MimetypeMismatchWarning)

freezer = Freezer(app)

# 2. Daftarkan hanya halaman GET yang aman untuk dirender (mengabaikan route POST seperti /delete)
@freezer.register_generator
def url_generator():
    yield '/'
    yield '/upload'
    yield '/about'

    # Render halaman detail hasil analisis yang ada di database/riwayat
    # Ambil ID analisis dari daftar file CSV di folder instance/analyses
    import os
    analyses_dir = os.path.join('instance', 'analyses')
    if os.path.exists(analyses_dir):
        for fname in os.listdir(analyses_dir):
            if fname.endswith('.csv'):
                analysis_id = fname.replace('.csv', '')
                yield f'/result/{analysis_id}'

if __name__ == '__main__':
    # only_registered=True mencegah Frozen-Flask mencoba membuka link /delete
    freezer.freeze(only_registered=True)