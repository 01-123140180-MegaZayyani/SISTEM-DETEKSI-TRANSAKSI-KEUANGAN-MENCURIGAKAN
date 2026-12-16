import os
import warnings
from flask_frozen import Freezer, MimetypeMismatchWarning
from app import app

# 1. Konfigurasi Frozen-Flask untuk GitHub Pages
app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = '_site'
app.config['FREEZER_DEFAULT_MIMETYPE'] = 'text/html'

# Abaikan warning ekstensi file yang wajar terjadi pada URL Flask tanpa .html
warnings.filterwarnings("ignore", category=MimetypeMismatchWarning)

# 2. Izinkan metode GET sementara pada route /delete khusus saat proses freeze
# agar Frozen-Flask tidak berhenti dengan error 405 Method Not Allowed
for rule in app.url_map.iter_rules():
    if 'delete' in rule.rule:
        rule.methods.add('GET')

freezer = Freezer(app)

# 3. Daftarkan halaman-halaman yang ingin dirender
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
    # Hapus folder hasil freeze untuk /delete dari _site agar bersih
    import shutil
    result_dir = os.path.join('_site', 'result')
    if os.path.exists(result_dir):
        for root, dirs, files in os.walk(result_dir):
            if 'delete' in dirs:
                shutil.rmtree(os.path.join(root, 'delete'))