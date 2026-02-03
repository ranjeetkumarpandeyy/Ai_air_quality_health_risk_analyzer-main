import matplotlib.pyplot as plt
import seaborn as sns

def plot_correlation_heatmap(df):
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("outputs/figures/correlation_heatmap.png")
    plt.show()

def plot_pm25_trend(df, city):
    city_df = df[df["city"] == city]
    plt.figure(figsize=(10,5))
    plt.plot(city_df["date"], city_df["pm2.5"])
    plt.title(f"PM25 Trend - {city}")
    plt.xlabel("Date")
    plt.ylabel("PM25")
    plt.tight_layout()
    plt.savefig("outputs/figures/pm25_trend.png")
    plt.show()
