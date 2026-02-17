"""
Flask Application for Spambot Detection
With MySQL database, admin panel, and interpretable AI predictions
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import mysql.connector
from mysql.connector import Error
import pickle
import numpy as np
import pandas as pd
import json
from datetime import datetime
from functools import wraps
import os
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'your_secret_key_here_change_in_production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',  # Change as needed
    'password': '',  # Change as needed
    'database': 'spambot_detection'
}

# Load trained model and scaler
try:
    with open('models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/model_metadata.json', 'r') as f:
        model_metadata = json.load(f)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"⚠ Warning: Could not load model - {str(e)}")
    model = None
    scaler = None
    model_metadata = None

# Database connection
def get_db_connection():
    """Create and return database connection"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None

# Initialize database
def init_database():
    """Initialize database and tables"""
    try:
        # Connect without database
        connection = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
        cursor = connection.cursor()
        
        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
        cursor.execute(f"USE {DB_CONFIG['database']}")
        
        # Create users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) UNIQUE NOT NULL,
                password VARCHAR(255) NOT NULL,
                email VARCHAR(100),
                is_admin BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(100),
                account_age_days INT,
                followers_count INT,
                following_count INT,
                total_posts INT,
                posts_per_day FLOAT,
                follower_following_ratio FLOAT,
                avg_likes_per_post INT,
                avg_retweets_per_post INT,
                has_profile_pic BOOLEAN,
                has_bio BOOLEAN,
                bio_length INT,
                has_url BOOLEAN,
                is_verified BOOLEAN,
                tweet_similarity_score FLOAT,
                hashtag_ratio FLOAT,
                mention_ratio FLOAT,
                url_ratio FLOAT,
                posting_time_variance FLOAT,
                reputation_score FLOAT,
                network_diversity FLOAT,
                default_profile BOOLEAN,
                prediction VARCHAR(20),
                confidence FLOAT,
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create model_training_logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_training_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                model_name VARCHAR(100),
                accuracy FLOAT,
                precision_score FLOAT,
                recall_score FLOAT,
                f1_score FLOAT,
                roc_auc FLOAT,
                training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                trained_by VARCHAR(50)
            )
        """)
        
        # Create default admin user if not exists
        cursor.execute("SELECT * FROM users WHERE username = 'admin'")
        if not cursor.fetchone():
            admin_password = generate_password_hash('admin123')
            cursor.execute(
                "INSERT INTO users (username, password, email, is_admin) VALUES (%s, %s, %s, %s)",
                ('admin', admin_password, 'admin@spambot.com', True)
            )
        
        connection.commit()
        cursor.close()
        connection.close()
        print("✓ Database initialized successfully")
        return True
        
    except Error as e:
        print(f"Error initializing database: {e}")
        return False

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Admin required decorator
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        if not session.get('is_admin'):
            flash('Admin access required', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        connection = get_db_connection()
        if connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            cursor.close()
            connection.close()
            
            if user and check_password_hash(user['password'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['is_admin'] = user['is_admin']
                flash('Login successful!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid credentials', 'error')
        else:
            flash('Database connection error', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        email = request.form.get('email')
        
        connection = get_db_connection()
        if connection:
            cursor = connection.cursor()
            try:
                hashed_password = generate_password_hash(password)
                cursor.execute(
                    "INSERT INTO users (username, password, email) VALUES (%s, %s, %s)",
                    (username, hashed_password, email)
                )
                connection.commit()
                flash('Registration successful! Please login.', 'success')
                return redirect(url_for('login'))
            except Error as e:
                flash('Username already exists or invalid data', 'error')
            finally:
                cursor.close()
                connection.close()
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard"""
    connection = get_db_connection()
    stats = {
        'total_predictions': 0,
        'spambots_detected': 0,
        'genuine_accounts': 0,
        'recent_predictions': []
    }
    
    if connection:
        cursor = connection.cursor(dictionary=True)
        
        # Get statistics
        cursor.execute("SELECT COUNT(*) as total FROM predictions")
        stats['total_predictions'] = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE prediction = 'Spambot'")
        stats['spambots_detected'] = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE prediction = 'Genuine'")
        stats['genuine_accounts'] = cursor.fetchone()['count']
        
        # Get recent predictions
        cursor.execute("""
            SELECT username, prediction, confidence, prediction_date 
            FROM predictions 
            ORDER BY prediction_date DESC 
            LIMIT 10
        """)
        stats['recent_predictions'] = cursor.fetchall()
        
        cursor.close()
        connection.close()
    
    return render_template('dashboard.html', stats=stats, model_metadata=model_metadata)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    """Prediction page"""
    if request.method == 'POST':
        try:
            # Get form data
            features = {
                'username': request.form.get('username', 'unknown'),
                'account_age_days': int(request.form.get('account_age_days')),
                'followers_count': int(request.form.get('followers_count')),
                'following_count': int(request.form.get('following_count')),
                'total_posts': int(request.form.get('total_posts')),
                'posts_per_day': float(request.form.get('posts_per_day')),
                'avg_likes_per_post': int(request.form.get('avg_likes_per_post')),
                'avg_retweets_per_post': int(request.form.get('avg_retweets_per_post')),
                'has_profile_pic': int(request.form.get('has_profile_pic', 0)),
                'has_bio': int(request.form.get('has_bio', 0)),
                'bio_length': int(request.form.get('bio_length')),
                'has_url': int(request.form.get('has_url', 0)),
                'is_verified': int(request.form.get('is_verified', 0)),
                'tweet_similarity_score': float(request.form.get('tweet_similarity_score')),
                'hashtag_ratio': float(request.form.get('hashtag_ratio')),
                'mention_ratio': float(request.form.get('mention_ratio')),
                'url_ratio': float(request.form.get('url_ratio')),
                'posting_time_variance': float(request.form.get('posting_time_variance')),
                'reputation_score': float(request.form.get('reputation_score')),
                'network_diversity': float(request.form.get('network_diversity')),
                'default_profile': int(request.form.get('default_profile', 0))
            }
            
            # Calculate derived features
            features['follower_following_ratio'] = features['followers_count'] / max(features['following_count'], 1)
            
            # Prepare features for prediction
            feature_order = model_metadata['feature_names']
            X = np.array([[features[feat] for feat in feature_order if feat != 'username']])
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Make prediction
            prediction = model.predict(X_scaled)[0]
            prediction_proba = model.predict_proba(X_scaled)[0]
            confidence = prediction_proba[prediction] * 100
            
            result = 'Spambot' if prediction == 1 else 'Genuine'
            
            # Save to database
            connection = get_db_connection()
            if connection:
                cursor = connection.cursor()
                cursor.execute("""
                    INSERT INTO predictions 
                    (username, account_age_days, followers_count, following_count, total_posts,
                     posts_per_day, follower_following_ratio, avg_likes_per_post, avg_retweets_per_post,
                     has_profile_pic, has_bio, bio_length, has_url, is_verified,
                     tweet_similarity_score, hashtag_ratio, mention_ratio, url_ratio,
                     posting_time_variance, reputation_score, network_diversity, default_profile,
                     prediction, confidence)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    features['username'], features['account_age_days'], features['followers_count'],
                    features['following_count'], features['total_posts'], features['posts_per_day'],
                    features['follower_following_ratio'], features['avg_likes_per_post'],
                    features['avg_retweets_per_post'], features['has_profile_pic'], features['has_bio'],
                    features['bio_length'], features['has_url'], features['is_verified'],
                    features['tweet_similarity_score'], features['hashtag_ratio'], features['mention_ratio'],
                    features['url_ratio'], features['posting_time_variance'], features['reputation_score'],
                    features['network_diversity'], features['default_profile'], result, confidence
                ))
                connection.commit()
                cursor.close()
                connection.close()
            
            return render_template('result.html', 
                                 result=result, 
                                 confidence=confidence,
                                 features=features,
                                 model_name=model_metadata['best_model_name'])
            
        except Exception as e:
            flash(f'Error during prediction: {str(e)}', 'error')
            return redirect(url_for('predict'))
    
    return render_template('predict.html')

@app.route('/batch-predict', methods=['GET', 'POST'])
@login_required
def batch_predict():
    """Batch prediction from CSV file"""
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and file.filename.endswith('.csv'):
            try:
                # Read CSV
                df = pd.read_csv(file)
                
                # Ensure required columns exist
                required_cols = [col for col in model_metadata['feature_names'] if col != 'username']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    flash(f'Missing columns: {", ".join(missing_cols)}', 'error')
                    return redirect(request.url)
                
                # Prepare features
                X = df[required_cols].values
                X_scaled = scaler.transform(X)
                
                # Make predictions
                predictions = model.predict(X_scaled)
                predictions_proba = model.predict_proba(X_scaled)
                
                df['prediction'] = ['Spambot' if p == 1 else 'Genuine' for p in predictions]
                df['confidence'] = [proba[pred] * 100 for pred, proba in zip(predictions, predictions_proba)]
                
                # Save results
                results_file = os.path.join(app.config['UPLOAD_FOLDER'], f'results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
                df.to_csv(results_file, index=False)
                
                flash(f'Batch prediction completed! {len(df)} accounts analyzed.', 'success')
                return render_template('batch_results.html', 
                                     results=df.to_dict('records'),
                                     total=len(df),
                                     spambots=len(df[df['prediction'] == 'Spambot']),
                                     genuine=len(df[df['prediction'] == 'Genuine']))
                
            except Exception as e:
                flash(f'Error processing file: {str(e)}', 'error')
                return redirect(request.url)
        else:
            flash('Please upload a CSV file', 'error')
            return redirect(request.url)
    
    return render_template('batch_predict.html')

@app.route('/admin')
@admin_required
def admin():
    """Admin panel"""
    connection = get_db_connection()
    data = {
        'users': [],
        'predictions': [],
        'training_logs': []
    }
    
    if connection:
        cursor = connection.cursor(dictionary=True)
        
        # Get all users
        cursor.execute("SELECT id, username, email, is_admin, created_at FROM users")
        data['users'] = cursor.fetchall()
        
        # Get recent predictions
        cursor.execute("""
            SELECT * FROM predictions 
            ORDER BY prediction_date DESC 
            LIMIT 50
        """)
        data['predictions'] = cursor.fetchall()
        
        # Get training logs
        cursor.execute("""
            SELECT * FROM model_training_logs 
            ORDER BY training_date DESC
        """)
        data['training_logs'] = cursor.fetchall()
        
        cursor.close()
        connection.close()
    
    return render_template('admin.html', data=data, model_metadata=model_metadata)

@app.route('/admin/train-model', methods=['POST'])
@admin_required
def train_model_admin():
    """Start model training from admin panel"""
    try:
        import subprocess
        import threading
        from datetime import datetime
        
        # Function to run training in background
        def run_training():
            connection = get_db_connection()
            if not connection:
                return
            
            cursor = connection.cursor()
            log_id = None
            
            try:
                # Log training start
                cursor.execute("""
                    INSERT INTO model_training_logs 
                    (model_name, accuracy, precision_score, recall_score, f1_score, training_status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, ('Training...', 0.0, 0.0, 0.0, 0.0, 'Training in progress...'))
                connection.commit()
                log_id = cursor.lastrowid
                
                # Run training script
                result = subprocess.run(
                    ['python', 'train_model_no_shap.py'],
                    capture_output=True,
                    text=True,
                    timeout=600  # 10 minute timeout
                )
                
                # Parse results from model metadata
                try:
                    with open('models/model_metadata.json', 'r') as f:
                        import json
                        metadata = json.load(f)
                    
                    metrics = metadata.get('metrics', {})
                    model_name = metadata.get('best_model_name', 'Unknown Model')
                    
                    # Update training log with results
                    cursor.execute("""
                        UPDATE model_training_logs 
                        SET model_name = %s,
                            accuracy = %s,
                            precision_score = %s,
                            recall_score = %s,
                            f1_score = %s,
                            training_status = %s
                        WHERE id = %s
                    """, (
                        model_name,
                        metrics.get('accuracy', 0) * 100,
                        metrics.get('precision', 0) * 100,
                        metrics.get('recall', 0) * 100,
                        metrics.get('f1_score', 0) * 100,
                        'Training completed successfully ✓',
                        log_id
                    ))
                    connection.commit()
                    
                    # Reload model after training
                    global model, scaler, model_metadata
                    model = pickle.load(open('models/best_model.pkl', 'rb'))
                    scaler = pickle.load(open('models/scaler.pkl', 'rb'))
                    with open('models/model_metadata.json', 'r') as f:
                        model_metadata = json.load(f)
                    
                except Exception as e:
                    cursor.execute("""
                        UPDATE model_training_logs 
                        SET training_status = %s
                        WHERE id = %s
                    """, (f'Error: {str(e)}', log_id))
                    connection.commit()
                    
            except subprocess.TimeoutExpired:
                if log_id:
                    cursor.execute("""
                        UPDATE model_training_logs 
                        SET training_status = %s
                        WHERE id = %s
                    """, ('Training timeout (exceeded 10 minutes)', log_id))
                    connection.commit()
                    
            except Exception as e:
                if log_id:
                    cursor.execute("""
                        UPDATE model_training_logs 
                        SET training_status = %s
                        WHERE id = %s
                    """, (f'Training failed: {str(e)}', log_id))
                    connection.commit()
            
            finally:
                cursor.close()
                connection.close()
        
        # Start training in background thread
        training_thread = threading.Thread(target=run_training)
        training_thread.daemon = True
        training_thread.start()
        
        return jsonify({
            'success': True, 
            'message': 'Model training started! Check the training logs tab for progress. This may take 2-5 minutes.'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/admin/training-status')
@admin_required
def training_status():
    """Get latest training status"""
    connection = get_db_connection()
    if not connection:
        return jsonify({'success': False, 'error': 'Database connection failed'}), 500
    
    cursor = connection.cursor(dictionary=True)
    
    # Get latest training log
    cursor.execute("""
        SELECT * FROM model_training_logs 
        ORDER BY training_date DESC 
        LIMIT 1
    """)
    latest_log = cursor.fetchone()
    
    cursor.close()
    connection.close()
    
    if latest_log:
        return jsonify({
            'success': True,
            'log': {
                'model_name': latest_log['model_name'],
                'accuracy': float(latest_log['accuracy']),
                'precision': float(latest_log['precision_score']),
                'recall': float(latest_log['recall_score']),
                'f1_score': float(latest_log['f1_score']),
                'status': latest_log['training_status'],
                'trained_at': latest_log['training_date'].strftime('%Y-%m-%d %H:%M:%S') if latest_log['training_date'] else 'N/A'
            }
        })
    else:
        return jsonify({'success': True, 'log': None})

@app.route('/admin/generate-dataset', methods=['POST'])
@admin_required
def generate_dataset_admin():
    """Generate new dataset from admin panel"""
    try:
        import subprocess
        
        # Run dataset generation script
        result = subprocess.run(
            ['python', 'generate_dataset_realistic.py'],
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout
        )
        
        if result.returncode == 0:
            return jsonify({
                'success': True,
                'message': 'Dataset generated successfully! You can now train the model.'
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Dataset generation failed: {result.stderr}'
            }), 500
            
    except subprocess.TimeoutExpired:
        return jsonify({
            'success': False,
            'error': 'Dataset generation timeout'
        }), 500
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        # Prepare features
        feature_order = model_metadata['feature_names']
        X = np.array([[data[feat] for feat in feature_order]])
        X_scaled = scaler.transform(X)
        
        # Make prediction
        prediction = model.predict(X_scaled)[0]
        prediction_proba = model.predict_proba(X_scaled)[0]
        confidence = prediction_proba[prediction] * 100
        
        result = 'Spambot' if prediction == 1 else 'Genuine'
        
        return jsonify({
            'success': True,
            'prediction': result,
            'confidence': float(confidence),
            'model': model_metadata['best_model_name']
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    # Initialize database
    init_database()
    
    # Create upload folder
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Run app
    print("\n" + "="*70)
    print("SPAMBOT DETECTION APPLICATION")
    print("="*70)
    print("\n✓ Server starting at http://localhost:5000")
    print("\nDefault Admin Credentials:")
    print("  Username: admin")
    print("  Password: admin123")
    print("\n" + "="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)