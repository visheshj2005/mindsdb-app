import os
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
from dotenv import load_dotenv
import mindsdb_sdk

# --- App and MindsDB Setup ---
load_dotenv()
app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flask_flashing' # Used for flashing messages

# Connect to MindsDB
try:
    server = mindsdb_sdk.connect(
        login=os.getenv('MINDSDB_EMAIL'),
        password=os.getenv('MINDSDB_PASSWORD')
    )
    print("✅ Successfully connected to MindsDB.")
    PROJECT = server.get_project('mindsdb')
except Exception as e:
    print(f"❌ Failed to connect to MindsDB: {e}")
    server = None
    PROJECT = None

# --- Web Routes ---

@app.route('/')
def index():
    """Renders the home page."""
    return render_template('index.html')

@app.route('/data', methods=['GET', 'POST'])
def data():
    """Handles data upload and viewing."""
    if not server:
        flash('MindsDB connection failed. Please check your credentials and server status.', 'danger')
        return render_template('data.html', tables=[])

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'warning')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'warning')
            return redirect(request.url)
        if file and file.filename.endswith('.csv'):
            try:
                df = pd.read_csv(file)
                # Sanitize table name (MindsDB requires valid identifier)
                table_name = os.path.splitext(file.filename)[0].replace('-', '_').replace(' ', '_')
                PROJECT.files.upload(f'{table_name}.csv', df, overwrite=True)
                flash(f'Successfully uploaded and created table "{table_name}"', 'success')
            except Exception as e:
                flash(f'Error uploading file: {e}', 'danger')
            return redirect(url_for('data'))

    tables = [t.name for t in PROJECT.files.list()]
    return render_template('data.html', tables=tables)

@app.route('/train', methods=['GET', 'POST'])
def train():
    """Handles model training."""
    if not server:
        flash('MindsDB connection not available.', 'danger')
        return render_template('train.html', tables=[])

    if request.method == 'POST':
        table_name = request.form['table_name']
        model_name = request.form['model_name']
        target_column = request.form['target_column']
        
        try:
            # Drop model if exists to allow retraining
            try:
                PROJECT.drop_model(model_name)
                flash(f'Dropped existing model: {model_name}', 'info')
            except:
                pass # Model didn't exist, which is fine
            
            # Create the new model
            query = f"""
                CREATE MODEL {model_name}
                FROM files (SELECT * FROM {table_name})
                PREDICT {target_column};
            """
            PROJECT.query(query).fetch()
            flash(f'Model "{model_name}" has started training!', 'success')
        except Exception as e:
            flash(f'Error training model: {e}', 'danger')
        return redirect(url_for('train'))

    tables = [t.name for t in PROJECT.files.list()]
    models = [{'name': m.name, 'status': m.get_status()} for m in PROJECT.models.list()]
    return render_template('train.html', tables=tables, models=models)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Handles making predictions."""
    if not server:
        flash('MindsDB connection not available.', 'danger')
        return render_template('predict.html', models=[])
        
    models_list = [m for m in PROJECT.models.list() if m.get_status() == 'complete']
    
    selected_model = None
    input_columns = []
    prediction = None

    if request.method == 'POST':
        model_name = request.form.get('model_name')
        selected_model = PROJECT.get_model(model_name)
        
        # Get input columns for the selected model
        description = selected_model.describe()
        # The target column is what we predict, so we don't need it as input
        target_column = description.get('target') 
        input_columns = [
            col['name'] for col in description.get('input_columns', [])
        ]
        
        # Check if this is the final prediction submission
        if 'predict_button' in request.form:
            try:
                where_clause = []
                for col in input_columns:
                    value = request.form.get(col)
                    # Handle numeric vs string values
                    if value.replace('.', '', 1).isdigit():
                         where_clause.append(f"{col} = {value}")
                    else:
                         where_clause.append(f"{col} = '{value}'")

                query = f"""
                    SELECT {target_column}
                    FROM mindsdb.{model_name}
                    WHERE {' AND '.join(where_clause)};
                """
                result = PROJECT.query(query).fetch()
                prediction = result.iloc[0][target_column]
                
            except Exception as e:
                flash(f'Error making prediction: {e}', 'danger')

    return render_template('predict.html', 
                           models=models_list, 
                           selected_model=selected_model,
                           input_columns=input_columns,
                           prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)