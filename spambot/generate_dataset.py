"""
Improved Dataset Generation Script for Spambot Detection
Generates more realistic data with overlapping patterns and noise
Target Accuracy: 80-85%
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ['datasets', 'models', 'static/css', 'static/js', 'static/images', 'uploads', 'templates']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)

def add_noise_to_features(value, noise_level=0.15):
    """Add random noise to make data more realistic"""
    noise = np.random.normal(0, noise_level)
    return max(0, value + noise * value)

def generate_genuine_users(n=5000):
    """Generate genuine user profiles with realistic variation"""
    users = []
    
    for i in range(n):
        # Add variety: some old users, some new users
        account_age_type = random.choices(['very_old', 'old', 'medium', 'new'], weights=[0.2, 0.3, 0.3, 0.2])[0]
        
        if account_age_type == 'very_old':
            account_age = np.random.randint(1000, 3650)
        elif account_age_type == 'old':
            account_age = np.random.randint(500, 1000)
        elif account_age_type == 'medium':
            account_age = np.random.randint(180, 500)
        else:  # new but genuine
            account_age = np.random.randint(90, 180)
        
        # Followers with realistic distribution (some genuine users have few followers)
        follower_type = random.choices(['micro', 'small', 'medium', 'large'], weights=[0.4, 0.3, 0.2, 0.1])[0]
        
        if follower_type == 'micro':
            followers = np.random.randint(10, 100)
            following = int(followers * np.random.uniform(0.8, 3.0))
        elif follower_type == 'small':
            followers = np.random.randint(100, 500)
            following = int(followers * np.random.uniform(0.6, 2.0))
        elif follower_type == 'medium':
            followers = np.random.randint(500, 2000)
            following = int(followers * np.random.uniform(0.5, 1.5))
        else:  # large
            followers = np.random.randint(2000, 10000)
            following = int(followers * np.random.uniform(0.3, 1.2))
        
        # Post frequency with variation
        posts_per_day = np.random.uniform(0.3, 8.0)  # Some genuine users post a lot
        total_posts = int(posts_per_day * account_age)
        total_posts = max(1, total_posts)
        
        # Engagement - varies widely
        engagement_rate = np.random.uniform(0.005, 0.08)
        avg_likes = max(0, int(followers * engagement_rate))
        avg_retweets = max(0, int(avg_likes * np.random.uniform(0.05, 0.4)))
        
        # Profile completeness - not all genuine users have complete profiles
        has_profile_pic = np.random.choice([0, 1], p=[0.1, 0.9])
        has_bio = np.random.choice([0, 1], p=[0.2, 0.8])
        bio_length = np.random.randint(30, 200) if has_bio else 0
        
        # URL and verification
        has_url = np.random.choice([0, 1], p=[0.65, 0.35])
        is_verified = np.random.choice([0, 1], p=[0.97, 0.03])
        
        # Posting patterns with overlap into bot territory
        tweet_similarity = add_noise_to_features(np.random.uniform(0.1, 0.5), 0.2)  # Can go higher
        hashtag_ratio = add_noise_to_features(np.random.uniform(0.05, 0.4), 0.2)
        mention_ratio = add_noise_to_features(np.random.uniform(0.05, 0.5), 0.2)
        url_ratio = add_noise_to_features(np.random.uniform(0.02, 0.35), 0.2)
        
        # Time patterns (some automation-like behavior)
        posting_time_variance = np.random.uniform(0.4, 1.0)  # Can be lower
        
        # Reputation
        reputation_score = np.random.uniform(0.45, 0.98)  # Some low reputation genuine users
        
        # Network diversity
        network_diversity = np.random.uniform(0.35, 0.95)
        
        # Default profile
        default_profile = np.random.choice([0, 1], p=[0.8, 0.2])
        
        users.append({
            'account_age_days': account_age,
            'followers_count': followers,
            'following_count': following,
            'total_posts': total_posts,
            'posts_per_day': round(posts_per_day, 2),
            'follower_following_ratio': round(followers / max(following, 1), 3),
            'avg_likes_per_post': avg_likes,
            'avg_retweets_per_post': avg_retweets,
            'has_profile_pic': has_profile_pic,
            'has_bio': has_bio,
            'bio_length': bio_length,
            'has_url': has_url,
            'is_verified': is_verified,
            'tweet_similarity_score': round(min(1.0, max(0, tweet_similarity)), 3),
            'hashtag_ratio': round(min(1.0, max(0, hashtag_ratio)), 3),
            'mention_ratio': round(min(1.0, max(0, mention_ratio)), 3),
            'url_ratio': round(min(1.0, max(0, url_ratio)), 3),
            'posting_time_variance': round(min(1.0, max(0, posting_time_variance)), 3),
            'reputation_score': round(min(1.0, max(0, reputation_score)), 3),
            'network_diversity': round(min(1.0, max(0, network_diversity)), 3),
            'default_profile': default_profile,
            'label': 0  # 0 = Genuine
        })
    
    return users

def generate_spambots(n=5000):
    """Generate spambot profiles with some overlap with genuine users"""
    bots = []
    
    for i in range(n):
        # Bot types with different characteristics
        bot_type = random.choices(
            ['aggressive', 'moderate', 'stealth', 'follower', 'content'],
            weights=[0.25, 0.25, 0.2, 0.15, 0.15]
        )[0]
        
        # Account age - some bots are older (stealth)
        if bot_type == 'stealth':
            account_age = np.random.randint(180, 800)  # Older to appear genuine
        elif bot_type == 'moderate':
            account_age = np.random.randint(60, 180)
        else:
            account_age = np.random.randint(1, 90)
        
        # Followers/Following patterns
        if bot_type == 'follower':
            followers = np.random.randint(5, 80)
            following = np.random.randint(2000, 8000)
        elif bot_type == 'stealth':
            # Stealth bots try to look normal
            followers = np.random.randint(100, 1000)
            following = int(followers * np.random.uniform(0.5, 2.0))
        elif bot_type == 'content':
            followers = np.random.randint(500, 3000)
            following = np.random.randint(50, 200)
        else:  # aggressive, moderate
            followers = np.random.randint(10, 500)
            following = np.random.randint(200, 5000)
        
        # Posting frequency
        if bot_type == 'aggressive':
            posts_per_day = np.random.uniform(40, 150)
        elif bot_type == 'stealth':
            posts_per_day = np.random.uniform(5, 15)  # Looks more normal
        else:
            posts_per_day = np.random.uniform(15, 50)
        
        total_posts = int(posts_per_day * account_age)
        total_posts = max(1, total_posts)
        
        # Engagement - typically low
        engagement_rate = np.random.uniform(0.0001, 0.015)
        avg_likes = max(0, int(followers * engagement_rate))
        avg_retweets = max(0, int(avg_likes * np.random.uniform(0.02, 0.2)))
        
        # Profile completeness
        if bot_type == 'stealth':
            has_profile_pic = np.random.choice([0, 1], p=[0.2, 0.8])
            has_bio = np.random.choice([0, 1], p=[0.3, 0.7])
            bio_length = np.random.randint(50, 120) if has_bio else 0
        else:
            has_profile_pic = np.random.choice([0, 1], p=[0.5, 0.5])
            has_bio = np.random.choice([0, 1], p=[0.6, 0.4])
            bio_length = np.random.randint(5, 60) if has_bio else 0
        
        # URL patterns
        has_url = np.random.choice([0, 1], p=[0.2, 0.8])  # Bots often have URLs
        is_verified = 0  # Bots are never verified
        
        # Posting patterns
        if bot_type == 'stealth':
            # Stealth bots try to appear human
            tweet_similarity = add_noise_to_features(np.random.uniform(0.3, 0.65), 0.2)
            hashtag_ratio = add_noise_to_features(np.random.uniform(0.2, 0.5), 0.15)
            mention_ratio = add_noise_to_features(np.random.uniform(0.15, 0.5), 0.15)
            url_ratio = add_noise_to_features(np.random.uniform(0.15, 0.6), 0.2)
            posting_time_variance = np.random.uniform(0.3, 0.7)  # More variation
            reputation_score = np.random.uniform(0.3, 0.6)  # Higher
            network_diversity = np.random.uniform(0.2, 0.5)
        else:
            tweet_similarity = add_noise_to_features(np.random.uniform(0.6, 0.95), 0.15)
            hashtag_ratio = add_noise_to_features(np.random.uniform(0.4, 0.85), 0.15)
            mention_ratio = add_noise_to_features(np.random.uniform(0.3, 0.75), 0.15)
            url_ratio = add_noise_to_features(np.random.uniform(0.4, 0.95), 0.15)
            posting_time_variance = np.random.uniform(0.05, 0.4)
            reputation_score = np.random.uniform(0.05, 0.45)
            network_diversity = np.random.uniform(0.05, 0.35)
        
        # Default profile
        if bot_type == 'stealth':
            default_profile = np.random.choice([0, 1], p=[0.6, 0.4])
        else:
            default_profile = np.random.choice([0, 1], p=[0.2, 0.8])
        
        bots.append({
            'account_age_days': account_age,
            'followers_count': followers,
            'following_count': following,
            'total_posts': total_posts,
            'posts_per_day': round(posts_per_day, 2),
            'follower_following_ratio': round(followers / max(following, 1), 3),
            'avg_likes_per_post': avg_likes,
            'avg_retweets_per_post': avg_retweets,
            'has_profile_pic': has_profile_pic,
            'has_bio': has_bio,
            'bio_length': bio_length,
            'has_url': has_url,
            'is_verified': is_verified,
            'tweet_similarity_score': round(min(1.0, max(0, tweet_similarity)), 3),
            'hashtag_ratio': round(min(1.0, max(0, hashtag_ratio)), 3),
            'mention_ratio': round(min(1.0, max(0, mention_ratio)), 3),
            'url_ratio': round(min(1.0, max(0, url_ratio)), 3),
            'posting_time_variance': round(min(1.0, max(0, posting_time_variance)), 3),
            'reputation_score': round(min(1.0, max(0, reputation_score)), 3),
            'network_diversity': round(min(1.0, max(0, network_diversity)), 3),
            'default_profile': default_profile,
            'label': 1  # 1 = Spambot
        })
    
    return bots

def main():
    print("=" * 70)
    print("REALISTIC SPAMBOT DETECTION DATASET GENERATION")
    print("Target Accuracy: 80-85%")
    print("=" * 70)
    
    print("\n[0/4] Creating necessary directories...")
    create_directories()
    
    print("\n[1/4] Generating genuine user profiles (with realistic variation)...")
    genuine_users = generate_genuine_users(5000)
    print(f"✓ Generated {len(genuine_users)} genuine user profiles")
    
    print("\n[2/4] Generating spambot profiles (with overlapping features)...")
    spambots = generate_spambots(5000)
    print(f"✓ Generated {len(spambots)} spambot profiles")
    
    print("\n[3/4] Combining and saving dataset...")
    all_users = genuine_users + spambots
    df = pd.DataFrame(all_users)
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to CSV
    output_path = 'datasets/spambot_dataset.csv'
    df.to_csv(output_path, index=False)
    
    print(f"✓ Dataset saved to: {output_path}")
    
    # Show statistics
    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    print(f"Total records: {len(df)}")
    print(f"Genuine users: {len(df[df['label'] == 0])} ({len(df[df['label'] == 0])/len(df)*100:.1f}%)")
    print(f"Spambots: {len(df[df['label'] == 1])} ({len(df[df['label'] == 1])/len(df)*100:.1f}%)")
    print(f"Features: {len(df.columns) - 1}")
    
    # Show feature overlap statistics
    print("\n" + "=" * 70)
    print("FEATURE OVERLAP ANALYSIS (Challenging for ML)")
    print("=" * 70)
    
    genuine = df[df['label'] == 0]
    bots = df[df['label'] == 1]
    
    print(f"\nAccount Age:")
    print(f"  Genuine: Mean={genuine['account_age_days'].mean():.0f}, Std={genuine['account_age_days'].std():.0f}")
    print(f"  Bots:    Mean={bots['account_age_days'].mean():.0f}, Std={bots['account_age_days'].std():.0f}")
    
    print(f"\nPosts Per Day:")
    print(f"  Genuine: Mean={genuine['posts_per_day'].mean():.1f}, Std={genuine['posts_per_day'].std():.1f}")
    print(f"  Bots:    Mean={bots['posts_per_day'].mean():.1f}, Std={bots['posts_per_day'].std():.1f}")
    
    print(f"\nTweet Similarity:")
    print(f"  Genuine: Mean={genuine['tweet_similarity_score'].mean():.3f}, Std={genuine['tweet_similarity_score'].std():.3f}")
    print(f"  Bots:    Mean={bots['tweet_similarity_score'].mean():.3f}, Std={bots['tweet_similarity_score'].std():.3f}")
    
    print(f"\nReputation Score:")
    print(f"  Genuine: Mean={genuine['reputation_score'].mean():.3f}, Std={genuine['reputation_score'].std():.3f}")
    print(f"  Bots:    Mean={bots['reputation_score'].mean():.3f}, Std={bots['reputation_score'].std():.3f}")
    
    print("\n" + "=" * 70)
    print("✓ REALISTIC DATASET GENERATION COMPLETED!")
    print("=" * 70)
    print("\nKey Features:")
    print("  • Added noise and variation to all features")
    print("  • Created 'stealth' bots that mimic genuine users")
    print("  • Added overlap between genuine users and bots")
    print("  • Included edge cases (new genuine users, old bots)")
    print("  • Multiple bot types with different behaviors")
    print("\nExpected Model Performance:")
    print("  • Accuracy: 80-85% (realistic)")
    print("  • Some misclassifications are expected")
    print("  • Challenge the model with hard cases")
    
    print("\n" + "=" * 70)
    print("Next Steps:")
    print("  1. Run: python train_model.py (or train_model_no_shap.py)")
    print("  2. Check confusion matrix - should show errors now")
    print("  3. Then run: python app.py")
    print("=" * 70)

if __name__ == "__main__":
    main()