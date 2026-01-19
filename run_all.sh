#!/bin/bash
# Complete Analysis Pipeline Runner
# Run all analysis steps in sequence

echo "=========================================="
echo "Digital Divide Predictor - Full Pipeline"
echo "=========================================="
echo ""

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "WARNING: Virtual environment not activated!"
    echo "Run: source venv/bin/activate"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Step 1: Run main analysis
echo "[1/4] Running complete analysis..."
python scripts/run_complete_analysis.py
if [ $? -ne 0 ]; then
    echo "ERROR: Analysis failed!"
    exit 1
fi
echo ""

# Step 2: Generate visualizations
echo "[2/4] Generating statistical visualizations..."
python visualization/create_visualizations.py
if [ $? -ne 0 ]; then
    echo "ERROR: Visualization generation failed!"
    exit 1
fi
echo ""

# Step 3: Create geographic maps
echo "[3/4] Creating geographic maps..."
python visualization/create_choropleth_maps_v2.py
if [ $? -ne 0 ]; then
    echo "ERROR: Map creation failed!"
    exit 1
fi
python visualization/create_pincode_heatmap.py
echo ""

# Step 4: Train ML models
echo "[4/4] Training ML models..."
python models/train_predictive_model.py
if [ $? -ne 0 ]; then
    echo "ERROR: ML training failed!"
    exit 1
fi
echo ""

echo "=========================================="
echo "✓ ALL TASKS COMPLETED SUCCESSFULLY!"
echo "=========================================="
echo ""
echo "Outputs saved to:"
echo "  - Visualizations: outputs/figures/"
echo "  - ML Models: outputs/models/"
echo "  - Results: outputs/results/"
echo ""
