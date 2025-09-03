from metaflow import FlowSpec, step, Parameter
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import t

class SupplierForecastFlow(FlowSpec):

    @step
    def start(self):
        # Load the data
        self.data = pd.read_csv('supplier.csv')

        # Convert YearMonth to datetime and extract the year
        self.data['YearMonth'] = pd.to_datetime(self.data['YearMonth'])
        self.data['Year'] = self.data['YearMonth'].dt.year

        # Group by Vendor, Mat_group, and Year and calculate the average price
        self.grouped_data = self.data.groupby(['Vendor', 'Mat_group', 'Year'])['AvgUnitPrice'].mean().reset_index()

        # Filter vendors with at least 2 data points
        vendor_counts = self.grouped_data['Vendor'].value_counts()
        self.valid_vendors = vendor_counts[vendor_counts >= 2].index
        self.invalid_vendors = vendor_counts[vendor_counts < 2].index
        self.filtered_data = self.grouped_data[self.grouped_data['Vendor'].isin(self.valid_vendors)]

        self.next(self.forecast)

    @step
    def forecast(self):
        # Print vendors excluded due to insufficient data points
        print("Vendors excluded due to insufficient data points:")
        for vendor in self.invalid_vendors:
            print(vendor)

        # Prepare results list
        self.results = []

        # Iterate over each vendor and perform linear regression forecasting
        for vendor in self.valid_vendors:
            vendor_data = self.filtered_data[self.filtered_data['Vendor'] == vendor]
            mat_group = vendor_data['Mat_group'].iloc[0]  # Get the material group for the vendor
            X = vendor_data[['Year']]
            y = vendor_data['AvgUnitPrice']

            # Fit linear regression model
            model = LinearRegression()
            model.fit(X, y)

            # Predict for the next three years (2024-2026)
            future_years = np.array(range(X['Year'].max() + 1, X['Year'].max() + 4)).reshape(-1, 1)
            future_predictions = model.predict(future_years)

            # Calculate confidence interval (80%)
            dof = X.shape[0] - 2  # degrees of freedom
            t_value = t.ppf(0.90, dof)  # 0.90 corresponds to 80% confidence level

            std_error = np.sqrt(np.sum((y - model.predict(X)) ** 2) / dof)
            interval = t_value * std_error

            lower_bound = future_predictions - interval
            upper_bound = future_predictions + interval

            # Store results
            for year, forecast, lower, upper in zip(future_years.flatten(), future_predictions.flatten(), lower_bound.flatten(), upper_bound.flatten()):
                self.results.append((vendor, mat_group, year, forecast, upper, lower))

        self.next(self.save_results)

    @step
    def save_results(self):
        # Convert results to DataFrame
        result_df = pd.DataFrame(self.results, columns=['Vendor', 'Mat_group', 'Year', 'Forecast', 'UpperBound', 'LowerBound'])

        # Save the results to a CSV file
        result_df.to_csv('forecast_results.csv', index=False)
        print("Results saved to forecast_results.csv")

        self.next(self.end)

    @step
    def end(self):
        print("Flow complete.")

if __name__ == '__main__':
    SupplierForecastFlow()
