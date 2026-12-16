import os
import warnings
from flask_frozen import Freezer, MimetypeMismatchWarning
from app import app

# 1. Konfigurasi Frozen-Flask untuk GitHub Pages
app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = '_site'
app.config['FREEZER_DEFAULT_MIMETYPE'] = 'text/html'
# Matikan crawler link otomatis agar tidak mengakses link form POST seperti /delete
app.config['FREEZER_FOLLOW_LINKS'] = False

# Abaikan warning ekstensi file yang wajar terjadi pada URL Flask tanpa .html
warnings.filterwarnings("ignore", category=MimetypeMismatchWarning)

freezer = Freezer(app)

# 2. Daftarkan hanya halaman GET yang aman untuk dirender
@freezer.register_generator
def url_generator():
    yield '/'
    yield '/upload'
    yield '/about'

    # Render halaman detail hasil analisis yang ada di folder instance/analyses
    analyses_dir = os.path.join('instance', 'analyses')
    if os.path.exists(analyses_dir):
        for fname in os.listdir(analyses_dir):
            if fname.endswith('.csv'):
                analysis_id = fname.replace('.csv', '')
                yield f'/result/{analysis_id}'

if __name__ == '__main__':
    freezer.freeze()