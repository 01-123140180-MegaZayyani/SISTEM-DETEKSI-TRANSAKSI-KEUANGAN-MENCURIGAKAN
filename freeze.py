from flask_frozen import Freezer
from app import app

# Sesuaikan URL statis agar relatif untuk GitHub Pages
app.config['FREEZER_RELATIVE_URLS'] = True
app.config['FREEZER_DESTINATION'] = '_site'

freezer = Freezer(app)

if __name__ == '__main__':
    freezer.freeze()