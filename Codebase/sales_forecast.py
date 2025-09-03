from metaflow import FlowSpec, step, Parameter
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

class XGBoostSalesForecastFlow(FlowSpec):

    @step
    def start(self):
        # Load data from CSV
        self.df = pd.read_csv('sales_withcatdesc.csv')
        self.next(self.train_models)

    @step
    def train_models(self):
        models = {}
        residuals = {}
        results = []

        for product_id in self.df['ProductId'].unique():
            # Filter data for the current product
            product_data = self.df[self.df['ProductId'] == product_id].copy()

            # Sort by Year and Month to ensure temporal order
            product_data.sort_values(by=['Year', 'Month'], inplace=True)

            # Split into train and test (last 2 years for test)
            split_year = product_data['Year'].max() - 1  # Split at the second last year
            train_data = product_data[product_data['Year'] <= split_year]
            test_data = product_data[product_data['Year'] > split_year]

            # Separate features and target variables
            X_train = train_data[['Year', 'Month']]
            y_train = train_data['SalesQuantity']
            X_test = test_data[['Year', 'Month']]
            y_test = test_data['SalesQuantity']

            # Initialize XGBoost regressor
            model = XGBRegressor(objective='reg:squarederror')

            # Fit the model
            model.fit(X_train, y_train)

            # Store the trained model
            models[product_id] = model

            # Calculate residuals on training set
            y_train_pred = model.predict(X_train)
            residuals[product_id] = y_train - y_train_pred

            # Predict on test set (just to evaluate MAE)
            y_pred = model.predict(X_test)

            # Calculate MAE (optional)
            mae = mean_absolute_error(y_test, y_pred)
            print(f"Product: {product_id}, MAE: {mae}")

        # Store models and residuals for future steps
        self.models = models
        self.residuals = residuals
        self.next(self.forecast_sales)

    @step
    def forecast_sales(self):
        forecast_results = []

        # Prepare future dates for forecasting (from July 2024 to June 2026)
        future_dates = pd.date_range(start='2024-07-01', end='2026-06-30', freq='M')
        future_df = pd.DataFrame({
            'Year': future_dates.to_series().dt.year,
            'Month': future_dates.to_series().dt.month
        })

        for product_id, model in self.models.items():
            # Predict for future dates
            future_df['ProductId'] = product_id
            future_df['Forecasted_Sales'] = model.predict(future_df[['Year', 'Month']])

            # Calculate prediction intervals using residuals
            residuals_std = np.std(self.residuals[product_id])
            z_score = 1.645  # for 90% confidence interval (1.645 standard deviations)
            future_df['Lower_Bound'] = future_df['Forecasted_Sales'] - z_score * residuals_std
            future_df['Upper_Bound'] = future_df['Forecasted_Sales'] + z_score * residuals_std

            # Append to results
            forecast_results.append(future_df.copy())

        # Combine all forecasts into a single DataFrame
        self.forecast_df = pd.concat(forecast_results, ignore_index=True)

        # Save results to CSV
        self.forecast_df.to_csv('sales_forecast_results_with_intervals.csv', index=False)

        self.next(self.end)

    @step
    def end(self):
        print("Sales forecast results with prediction intervals saved to 'sales_forecast_results_with_intervals.csv'")

if __name__ == '__main__':
    XGBoostSalesForecastFlow()
