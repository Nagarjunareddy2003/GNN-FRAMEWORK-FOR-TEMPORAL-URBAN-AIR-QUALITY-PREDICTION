import pandas as pd
from st_aggrid import AgGrid, GridOptionsBuilder
 


class DataTable:
    """Class to handle dataset loading and displaying with AgGrid."""

    def __init__(self, df):
        self.df = df

    def display_table(self):
        df_preview = self.df

        gb = GridOptionsBuilder.from_dataframe(df_preview)
        gb.configure_default_column(
            groupable=True, value=True, enableRowGroup=True, editable=False
        )

        # Custom Styling
        gb.configure_grid_options(
            rowHeight=40,
            headerHeight=60,
            domLayout="autoHeight",
            suppressHorizontalScroll=True,
            enableSorting=True,
            enableFilter=True,
            rowSelection="multiple",
            suppressColumnVirtualisation=True,  # Prevent stretching
        )

        grid_options = gb.build()
        num_rows = len(df_preview)
        max_table_height = 600  # Adjust this as needed
        final_height = min(num_rows * 90, max_table_height)

        custom_css = {
            ".ag-header": {
                "background-color": "#0047AB",
                "color": "#FFFFFF",
                "font-size": "16px",
                "font-weight": "bold",
                "text-align": "center",
                "border-bottom": "2px solid #CCCCCC",
                "padding": "10px",
            },
            ".ag-header-cell": {
                "background-color": "#0047AB !important",
                "color": "#FFFFFF !important",
                "border": "none",
                "padding": "5px",
                "height": "50px",
                "display": "flex",
                "align-items": "center",
                "justify-content": "center",
            },
            ".ag-row-odd": {
                "background-color": "#F8F9FA",
            },
            ".ag-row-even": {
                "background-color": "#E9ECEF",
            },
            ".ag-body": {
                "border": "2px solid #CCCCCC",
            },
            ".ag-cell": {
                "font-size": "14px",
                "color": "#333333",
                "border-right": "1px solid #CCCCCC",  # Add grid lines to cells
            },
            ".ag-row-hover": {
                "background-color": "#D1E8FF !important",  # Light blue hover
            },
            ".ag-cell-focus": {
                "border": "none !important",  # Remove black border on focus
            },
            ".ag-body-viewport": {
                "background-color": "#FFFFFF !important",  # White background for empty space
            },
            ".ag-center-cols-viewport": {
                "background-color": "#FFFFFF !important",  # White background for empty space
                "border-right": "1px solid #CCCCCC",  # Extend grid lines to the end
            },
        }

        # Apply AgGrid with Custom Styling
        AgGrid(
            df_preview,
            gridOptions=grid_options,
            enable_enterprise_modules=True,
            theme="balham",
            height=final_height,
            custom_css=custom_css,
        )

    def display_table_new(self):
        df_preview = self.df.head(100)

        gb = GridOptionsBuilder.from_dataframe(df_preview)
        gb.configure_default_column(
            groupable=True,
            value=True,
            enableRowGroup=True,
            editable=False,
            # Do not include `flex=1`
        )

        num_rows = len(df_preview)
        num_columns = len(df_preview.columns)
        base_column_width = 200
        total_columns_width = num_columns * base_column_width
        max_table_height = 500
        final_height = min(num_rows * 140, max_table_height)

        gb.configure_grid_options(
            rowHeight=40,
            headerHeight=70,
            domLayout="normal",
            suppressHorizontalScroll=False,
            enableSorting=True,
            enableFilter=True,
            rowSelection="multiple",
            suppressColumnVirtualisation=True,
        )

        grid_options = gb.build()

        custom_css = {
            # same CSS as before...
        }

        AgGrid(
            df_preview,
            gridOptions=grid_options,
            enable_enterprise_modules=True,
            theme="balham",
            height=final_height,
            custom_css=custom_css,
            width="100%",  # Let it take full width of Streamlit container
            fit_columns_on_grid_load=False  # Important for scroll
        )


