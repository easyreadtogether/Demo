CSS = """
.section-box {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 20px;
    margin-top: 20px;
    background: #fafafa;
}
.results-container { max-width: 100%; font-family: Arial, sans-serif; }
.results-container h2, .results-container h3 {
    text-align: center; color: #333; margin-bottom: 25px;
    padding-bottom: 12px; border-bottom: 2px solid #0066cc;
}
.sentence-row {
    display: flex; align-items: center; padding: 15px; margin-bottom: 12px;
    background: white; border-radius: 10px; border-left: 4px solid #ddd;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}
.sentence-row.highlighted { background: #e6f3ff; border-left: 4px solid #0066cc; }
.icon-col { flex: 0 0 100px; text-align: center; margin-right: 20px; }
.icon-col img { max-width: 80px; max-height: 80px; border-radius: 8px; }
.icon-col .placeholder {
    width: 80px; height: 80px; background: #eee; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    color: #999; font-size: 12px;
}
.text-col { flex: 1; }
.text-col p { margin: 0; font-size: 16px; line-height: 1.5; color: #333; }
.badge {
    display: inline-block; background: #0066cc; color: white;
    padding: 2px 8px; border-radius: 10px; font-size: 11px; margin-bottom: 6px;
}
.error-box { background: #fee; border: 1px solid #fcc; color: #c00; padding: 12px; border-radius: 8px; }
"""
