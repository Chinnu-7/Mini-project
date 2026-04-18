import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from textblob import TextBlob
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from collections import Counter
pio.renderers.default = "browser"

# Download required NLTK data
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Step 1: Load the dataset with error handling
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        if 'full_text' not in data.columns:
            return None, "CSV file must contain a 'full_text' column."
        return data, None
    except FileNotFoundError:
        return None, "File not found."
    except Exception as e:
        return None, f"Error loading file: {str(e)}"

# Step 2: Preprocessing function
def preprocess_text(text, custom_stop_words=None):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[^a-zA-Z\s]', '', text, re.I).lower()
    stop_words_set = stop_words.union(custom_stop_words if custom_stop_words else set())
    tokens = [word for word in text.split() if word not in stop_words_set]
    return ' '.join(tokens)

# Step 3: Sentiment Analysis
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0:
        return 'Positive'
    elif polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

# Step 4: Extract key terms
def extract_key_terms(text_data, max_features=50):
    vectorizer = CountVectorizer(max_features=max_features, stop_words='english')
    terms_matrix = vectorizer.fit_transform(text_data)
    return vectorizer, terms_matrix, vectorizer.get_feature_names_out()

# Step 5: Perform LDA
def perform_lda(text_data, num_topics=5):
    vectorizer = CountVectorizer(stop_words='english')
    dtm = vectorizer.fit_transform(text_data)
    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
    lda.fit(dtm)
    return lda, vectorizer, dtm

# Step 6: Get topics
def get_topics(lda, vectorizer, num_words=10):
    terms = vectorizer.get_feature_names_out()
    topics = []
    for index, topic in enumerate(lda.components_):
        top_terms_idx = topic.argsort()[-num_words:][::-1]
        top_terms = [terms[i] for i in top_terms_idx]
        topics.append(f"Topic #{index + 1}: {', '.join(top_terms)}")
    return topics

# Step 7: Analyze and export results
def analyze_data(file_path='generativeaiopinion.csv', num_topics=5, max_terms=50, custom_stop_words=None, progress_callback=None):
    data, error = load_data(file_path)
    if data is None:
        return None, None, None, None, None, None, error

    # Preprocess text
    if progress_callback:
        progress_callback(10, "Preprocessing text...")
    data['text_clean'] = [preprocess_text(text, custom_stop_words) for text in tqdm(data['full_text'], desc="Preprocessing")]

    # Sentiment analysis
    if progress_callback:
        progress_callback(30, "Performing sentiment analysis...")
    data['sentiment'] = [get_sentiment(text) for text in tqdm(data['text_clean'], desc="Sentiment Analysis")]

    # Extract key terms
    if progress_callback:
        progress_callback(50, "Extracting key terms...")
    vectorizer, terms_matrix, terms = extract_key_terms(data['text_clean'], max_features=max_terms)

    # Perform LDA
    if progress_callback:
        progress_callback(70, "Performing LDA...")
    lda, vectorizer_lda, dtm = perform_lda(data['text_clean'], num_topics)
    topics = get_topics(lda, vectorizer_lda)

    # Topic proportions
    if progress_callback:
        progress_callback(90, "Calculating topic proportions...")
    topic_proportions = lda.transform(dtm)
    avg_topic_proportions = topic_proportions.mean(axis=0)

    # Document topic distribution
    topic_df = pd.DataFrame(topic_proportions, columns=[f"Topic {i+1}" for i in range(num_topics)])
    topic_df['Dominant Topic'] = topic_df.idxmax(axis=1)
    data = pd.concat([data, topic_df], axis=1)

    # Export results
    output_file = 'analysis_results.csv'
    data.to_csv(output_file, index=False)

    if progress_callback:
        progress_callback(100, "Analysis completed!")
    return data, terms, terms_matrix, topics, avg_topic_proportions, num_topics, None

# GUI Class
class TextAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Generative AI Opinion Analyzer")
        self.root.geometry("1000x700")
        self.root.configure(bg="#2b2b2b")

        # Style configuration
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TButton", font=("Helvetica", 12), padding=10, background="#4CAF50", foreground="white")
        style.map("TButton", background=[('active', '#45a049')])
        style.configure("TLabel", font=("Helvetica", 14), background="#2b2b2b", foreground="white")
        style.configure("TFrame", background="#2b2b2b")
        style.configure("TEntry", fieldbackground="#3c3c3c", foreground="white")
        style.configure("TCombobox", fieldbackground="#3c3c3c", foreground="white")
        style.configure("TNotebook", background="#2b2b2b", foreground="white")
        style.configure("TNotebook.Tab", font=("Helvetica", 12), padding=[10, 5], background="#3c3c3c", foreground="white")
        style.map("TNotebook.Tab", background=[('selected', '#4CAF50')])
        style.configure("TProgressbar", background="#4CAF50", troughcolor="#3c3c3c")

        # Header Frame
        self.header_frame = ttk.Frame(self.root)
        self.header_frame.pack(fill=tk.X, pady=10)
        self.header_label = ttk.Label(self.header_frame, text="Generative AI Opinion Analyzer", font=("Helvetica", 20, "bold"))
        self.header_label.pack()

        # Main Frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Left Panel (Controls)
        self.controls_frame = ttk.Frame(self.main_frame, padding="10", relief="raised", borderwidth=2)
        self.controls_frame.grid(row=0, column=0, sticky=(tk.N, tk.W), padx=5, pady=5)

        # File selection
        self.file_label = ttk.Label(self.controls_frame, text="No file selected")
        self.file_label.grid(row=0, column=0, pady=5, sticky=tk.W)
        self.file_btn = ttk.Button(self.controls_frame, text="Select CSV File", command=self.load_file)
        self.file_btn.grid(row=1, column=0, pady=5, sticky=tk.W)

        # Number of topics
        self.topics_label = ttk.Label(self.controls_frame, text="Number of Topics:")
        self.topics_label.grid(row=2, column=0, pady=5, sticky=tk.W)
        self.topics_entry = ttk.Entry(self.controls_frame, width=10)
        self.topics_entry.insert(0, "5")
        self.topics_entry.grid(row=3, column=0, pady=5, sticky=tk.W)

        # Number of top terms
        self.terms_label = ttk.Label(self.controls_frame, text="Number of Top Terms:")
        self.terms_label.grid(row=4, column=0, pady=5, sticky=tk.W)
        self.terms_entry = ttk.Entry(self.controls_frame, width=10)
        self.terms_entry.insert(0, "50")
        self.terms_entry.grid(row=5, column=0, pady=5, sticky=tk.W)

        # Custom Stop Words
        self.stopwords_label = ttk.Label(self.controls_frame, text="Custom Stop Words:")
        self.stopwords_label.grid(row=6, column=0, pady=5, sticky=tk.W)
        self.stopwords_btn = ttk.Button(self.controls_frame, text="Add Stop Word", command=self.add_stopword)
        self.stopwords_btn.grid(row=7, column=0, pady=5, sticky=tk.W)

        # Analyze button
        self.analyze_btn = ttk.Button(self.controls_frame, text="Analyze", command=self.start_analysis)
        self.analyze_btn.grid(row=8, column=0, pady=20, sticky=tk.W)

        # Right Panel (Results)
        self.results_frame = ttk.Frame(self.main_frame, padding="10", relief="raised", borderwidth=2)
        self.results_frame.grid(row=0, column=1, sticky=(tk.N, tk.E, tk.S, tk.W), padx=5, pady=5)
        self.main_frame.columnconfigure(1, weight=1)
        self.main_frame.rowconfigure(0, weight=1)

        # Tabbed Interface
        self.notebook = ttk.Notebook(self.results_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Sentiment Tab
        self.sentiment_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.sentiment_tab, text="Sentiment")
        self.sentiment_text = tk.Text(self.sentiment_tab, height=5, width=80, font=("Helvetica", 11), bg="#3c3c3c", fg="white", borderwidth=1, relief="solid")
        self.sentiment_text.pack(pady=5, fill=tk.X)
        self.sentiment_plot_frame = ttk.Frame(self.sentiment_tab)
        self.sentiment_plot_frame.pack(fill=tk.BOTH, expand=True)

        # Word Cloud Tab
        self.wordcloud_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.wordcloud_tab, text="Word Cloud")
        self.wordcloud_text = tk.Text(self.wordcloud_tab, height=5, width=80, font=("Helvetica", 11), bg="#3c3c3c", fg="white", borderwidth=1, relief="solid")
        self.wordcloud_text.pack(pady=5, fill=tk.X)
        self.wordcloud_plot_frame = ttk.Frame(self.wordcloud_tab)
        self.wordcloud_plot_frame.pack(fill=tk.BOTH, expand=True)

        # Topics Tab
        self.topics_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.topics_tab, text="Topics")
        self.topics_text = tk.Text(self.topics_tab, height=5, width=80, font=("Helvetica", 11), bg="#3c3c3c", fg="white", borderwidth=1, relief="solid")
        self.topics_text.pack(pady=5, fill=tk.X)
        self.topics_plot_frame = ttk.Frame(self.topics_tab)
        self.topics_plot_frame.pack(fill=tk.BOTH, expand=True)

        # Progress bar
        self.progress = ttk.Progressbar(self.results_frame, length=400, mode='determinate')
        self.progress.pack(pady=10)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        self.status_bar = ttk.Label(self.results_frame, textvariable=self.status_var, relief="sunken", anchor=tk.W, foreground="white")
        self.status_bar.pack(fill=tk.X, pady=5)

        # Custom stop words
        self.custom_stop_words = set()

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            self.file_path = file_path
            self.file_label.config(text=f"Selected: {os.path.basename(file_path)}")
            self.status_var.set(f"Loaded file: {os.path.basename(file_path)}")

    def add_stopword(self):
        stopword = tk.simpledialog.askstring("Input", "Enter a stop word to exclude:", parent=self.root)
        if stopword:
            self.custom_stop_words.add(stopword.lower())
            self.status_var.set(f"Added stop word: {stopword}")

    def update_progress(self, value, message):
        self.progress['value'] = value
        self.status_var.set(message)
        self.root.update()

    def start_analysis(self):
        if not hasattr(self, 'file_path'):
            messagebox.showerror("Error", "Please select a CSV file first!")
            return
        try:
            num_topics = int(self.topics_entry.get())
            max_terms = int(self.terms_entry.get())
            if num_topics <= 0 or max_terms <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers for topics and terms!")
            return

        self.analyze_btn.config(state='disabled')
        self.progress['value'] = 0
        self.sentiment_text.delete(1.0, tk.END)
        self.wordcloud_text.delete(1.0, tk.END)
        self.topics_text.delete(1.0, tk.END)
        for widget in self.sentiment_plot_frame.winfo_children():
            widget.destroy()
        for widget in self.wordcloud_plot_frame.winfo_children():
            widget.destroy()
        for widget in self.topics_plot_frame.winfo_children():
            widget.destroy()
        threading.Thread(target=self.run_analysis, args=(self.file_path, num_topics, max_terms), daemon=True).start()

    def run_analysis(self, file_path, num_topics, max_terms):
        data, terms, terms_matrix, topics, avg_topic_proportions, num_topics, error = analyze_data(
            file_path, num_topics, max_terms, self.custom_stop_words, self.update_progress
        )
        if error:
            messagebox.showerror("Error", error)
            self.status_var.set("Analysis failed")
            self.analyze_btn.config(state='normal')
            return

        # Sentiment Analysis Results
        sentiment_counts = data['sentiment'].value_counts()
        total = sentiment_counts.sum()
        self.sentiment_text.insert(tk.END, "Sentiment Analysis Results:\n")
        for label, count in sentiment_counts.items():
            percentage = (count / total * 100) if total > 0 else 0
            self.sentiment_text.insert(tk.END, f"{label}: {count} ({percentage:.2f}%)\n")

        # Sentiment Plot
        fig_sentiment = go.Figure(data=[
            go.Pie(labels=sentiment_counts.index, values=sentiment_counts.values, hole=0.3,
                   marker_colors=px.colors.sequential.Blues)
        ])
        fig_sentiment.update_layout(title="Sentiment Distribution", paper_bgcolor="#3c3c3c", font_color="white")
        self.plotly_plot(fig_sentiment, self.sentiment_plot_frame)

        # Word Cloud Results
        all_words = ' '.join(data['text_clean']).split()
        word_counts = Counter(all_words)
        top_words = word_counts.most_common(10)
        self.wordcloud_text.insert(tk.END, "Word Cloud Analysis Results:\n")
        self.wordcloud_text.insert(tk.END, "Top 10 Most Frequent Words:\n")
        for word, count in top_words:
            self.wordcloud_text.insert(tk.END, f"{word}: {count}\n")

        # Top Terms Plot
        term_counts = pd.DataFrame({'Term': terms, 'Count': terms_matrix.sum(axis=0).A1})
        term_counts = term_counts.sort_values(by='Count', ascending=False).head(max_terms)
        fig_terms = px.bar(term_counts, x='Count', y='Term', orientation='h',
                           title="Top Terms Frequency",
                           color='Count', color_continuous_scale='Blues')
        fig_terms.update_layout(paper_bgcolor="#3c3c3c", plot_bgcolor="#3c3c3c", font_color="white",
                                yaxis={'tickmode': 'linear'})
        self.plotly_plot(fig_terms, self.wordcloud_plot_frame)

        # Topics Results
        self.topics_text.insert(tk.END, "LDA Topic Modeling Results:\n")
        for topic in topics:
            self.topics_text.insert(tk.END, f"{topic}\n")

        # Topic Proportions Plot
        fig_topics = px.bar(x=[f"Topic {i+1}" for i in range(num_topics)], y=avg_topic_proportions,
                            title="Proportions of Different Topics",
                            labels={'x': 'Topic', 'y': 'Proportion'},
                            color=avg_topic_proportions, color_continuous_scale='Blues')
        fig_topics.update_layout(paper_bgcolor="#3c3c3c", plot_bgcolor="#3c3c3c", font_color="white")
        self.plotly_plot(fig_topics, self.topics_plot_frame)

        self.status_var.set("Analysis completed! Check the tabs for results.")
        self.analyze_btn.config(state='normal')

    def plotly_plot(self, fig, frame):
        from plotly.io import to_html
        import webbrowser
        from tkinter import Label
        html_str = to_html(fig, include_plotlyjs='cdn', full_html=False)
        html_file = "temp_plot.html"
        with open(html_file, 'w') as f:
            f.write(f"<html><body>{html_str}</body></html>")
        webbrowser.open(f"file://{os.path.abspath(html_file)}")
        Label(frame, text="Plot opened in browser", bg="#3c3c3c", fg="white", font=("Helvetica", 12)).pack()

if __name__ == "__main__":
    root = tk.Tk()
    app = TextAnalysisApp(root)
    root.mainloop()