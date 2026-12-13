import pandas as pd
import matplotlib.pyplot as plt


def analyzeTarget(df, target="Churn"):

    # Count each category
    counts = df[target].value_counts()

    # Calculate percentages
    percentages = df[target].value_counts(normalize=True) * 100

    # Create report
    report = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages.round(2)
    })

    print("========== TARGET DISTRIBUTION ==========")
    print(report)
    print("========== TARGET DISTRIBUTION ==========")
    # Visualization
    counts.plot(kind="bar", rot=0)

    plt.title(f"{target} Distribution")
    plt.xlabel(target)
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"figures/{target}_distribution.png", dpi=300, bbox_inches="tight")
    # plt.show()

    return report



def analyzeCategoricalFeature(df, feature, target="Churn"):

    # Calculate percentages
    percentages = pd.crosstab(
        df[feature],
        df[target],
        normalize="index"
    ) * 100

    print(f"========== {feature} vs {target} ==========")
    print(percentages.round(2))

    # Visualize results
    percentages.plot(kind="bar", stacked=True)

    plt.title(f"{feature} vs {target}")
    plt.xlabel(feature)
    plt.ylabel("Percentage (%)")
    plt.legend(title=target)
    plt.tight_layout()
    plt.savefig(f"figures/{feature}_{target}_distribution.png", dpi=300, bbox_inches="tight")
    # plt.show()

    return percentages





def analyzeNumericalFeature(df, feature, target="Churn"):

    # Calculate descriptive statistics
    report = df.groupby(target)[feature].describe()

    print(f"========== {feature} vs {target} ==========")
    print(report)

    # Visualize using boxplot
    df.boxplot(
        column=feature,
        by=target
    )

    plt.title(f"{feature} Distribution by {target}")
    plt.suptitle("")
    plt.xlabel(target)
    plt.ylabel(feature)
    plt.tight_layout()
    plt.savefig(f"figures/boxPlot_{feature}_{target}_distribution.png", dpi=300, bbox_inches="tight")
    # plt.show()

    return report