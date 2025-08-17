import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import re
import ast
from typing import Dict, List, Tuple
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# Initialize LLM for explanations
@st.cache_resource
def get_llm():
    return OllamaLLM(model="gemma:2b")

# Enhanced explanation prompt template
EXPLANATION_PROMPT = PromptTemplate(
    input_variables=["code", "time_complexity", "space_complexity", "detected_patterns"],
    template="""
    Explain in very simple terms why this code has {time_complexity} time complexity and {space_complexity} space complexity.

    Code:
    {code}

    Detected patterns: {detected_patterns}

    For each complexity:
    1. Give a clear, beginner-friendly explanation in 2-3 sentences
    2. Use simple analogies (like reading books, searching drawers, etc.)
    3. Focus on WHY this complexity occurs, not just what it is
    4. Mention what part of the code causes this complexity

    Format your response as:
    TIME: [explanation with analogy]
    SPACE: [explanation with analogy]
    """
)

# Optimization tips prompt
OPTIMIZATION_PROMPT = PromptTemplate(
    input_variables=["code", "time_complexity", "space_complexity", "detected_patterns"],
    template="""
    Based on this code analysis, provide 2-3 specific optimization tips:

    Code:
    {code}
    
    Time Complexity: {time_complexity}
    Space Complexity: {space_complexity}
    Patterns: {detected_patterns}

    Give practical, actionable advice for improving performance. 
    Be specific about what to change and why it would help.
    If the code is already optimal, mention that and explain why.

    Format as numbered list:
    1. [tip]
    2. [tip]
    3. [tip]
    """
)

# Rule-based complexity analysis (enhanced)
class ComplexityAnalyzer:
    def __init__(self):
        self.complexity_patterns = {
            # Time complexity patterns
            'triple_nested': r'for\s+\w+.*?for\s+\w+.*?for\s+\w+',
            'nested_loops': r'for\s+\w+.*?for\s+\w+',
            'single_loop': r'for\s+\w+.*?in.*?range\s*\(\s*\w+\s*\)',
            'while_loop': r'while\s+.*?:',
            'recursion': r'def\s+(\w+).*?:\s*.*?\1\s*\(',
            'binary_search': r'(mid|middle).*?=.*?(left.*?right|start.*?end)',
            'sorting': r'(sort|sorted)\s*\(',
            'dict_lookup': r'\w+\[.*?\]',
            'list_append': r'\.append\s*\(',
            'list_extend': r'\.extend\s*\(',
            'fibonacci_pattern': r'fibonacci.*?\(.*?n.*?-.*?1.*?\).*?fibonacci.*?\(.*?n.*?-.*?2.*?\)',
        }
        
        self.space_patterns = {
            'list_creation': r'\[\s*.*?\s*for\s+.*?\s+in\s+.*?\]',
            'dict_creation': r'\{\s*.*?\s*for\s+.*?\s+in\s+.*?\}',
            'recursive_calls': r'def\s+(\w+).*?:\s*.*?\1\s*\(',
            'matrix_2d': r'\[\s*\[.*?\].*?\]',
            'matrix_3d': r'\[\s*\[\s*\[.*?\].*?\].*?\]',
            'array_allocation': r'np\.zeros\s*\(|np\.ones\s*\(|np\.array\s*\(',
            'string_concatenation': r'\+.*?["\']',
        }
    
    def count_loop_depth(self, code: str) -> int:
        """Count maximum nested loop depth"""
        lines = code.split('\n')
        max_depth = 0
        current_depth = 0
        
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('for ') or stripped.startswith('while '):
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif stripped == '' or not line.startswith(' ' * (current_depth * 4)):
                current_depth = max(0, current_depth - 1)
        
        return max_depth

    def analyze_code(self, code: str) -> Dict:
        """Enhanced rule-based analysis with pattern detection"""
        lines = code.split('\n')
        
        # Count various patterns
        triple_nested = len(re.findall(self.complexity_patterns['triple_nested'], code, re.DOTALL))
        nested_loop_count = len(re.findall(self.complexity_patterns['nested_loops'], code, re.DOTALL))
        single_loop_count = len(re.findall(self.complexity_patterns['single_loop'], code))
        recursion_count = len(re.findall(self.complexity_patterns['recursion'], code, re.DOTALL))
        fibonacci_pattern = len(re.findall(self.complexity_patterns['fibonacci_pattern'], code, re.DOTALL))
        
        loop_depth = self.count_loop_depth(code)
        
        detected_patterns = []
        
        # Determine time complexity with more precision
        time_complexity = "O(1)"
        
        if fibonacci_pattern > 0 or ('fibonacci' in code.lower() and recursion_count > 0):
            time_complexity = "O(2ᴺ)"
            detected_patterns.append("Fibonacci recursion (exponential growth)")
        elif triple_nested > 0 or loop_depth >= 3:
            time_complexity = "O(N³)"
            detected_patterns.append(f"Triple nested loops (depth: {loop_depth})")
        elif nested_loop_count > 0 or loop_depth == 2:
            time_complexity = "O(N²)"
            detected_patterns.append("Double nested loops (quadratic growth)")
        elif single_loop_count > 0 or len(re.findall(self.complexity_patterns['while_loop'], code)) > 0:
            time_complexity = "O(N)"
            detected_patterns.append("Single loop iteration (linear growth)")
        elif recursion_count > 0:
            if 'binary' in code.lower() or 'divide' in code.lower():
                time_complexity = "O(log N)"
                detected_patterns.append("Divide-and-conquer recursion")
            else:
                time_complexity = "O(N)"
                detected_patterns.append("Linear recursion")
        elif re.search(self.complexity_patterns['binary_search'], code, re.IGNORECASE):
            time_complexity = "O(log N)"
            detected_patterns.append("Binary search pattern (halving search space)")
        elif re.search(self.complexity_patterns['sorting'], code):
            time_complexity = "O(N log N)"
            detected_patterns.append("Built-in sorting operation")
        
        # Enhanced space complexity analysis
        space_complexity = "O(1)"
        
        if len(re.findall(self.space_patterns['matrix_3d'], code)) > 0:
            space_complexity = "O(N³)"
            detected_patterns.append("3D matrix/array creation")
        elif len(re.findall(self.space_patterns['matrix_2d'], code)) > 0:
            space_complexity = "O(N²)"
            detected_patterns.append("2D matrix/array creation")
        elif (len(re.findall(self.space_patterns['list_creation'], code)) > 0 or 
              len(re.findall(self.space_patterns['dict_creation'], code)) > 0):
            space_complexity = "O(N)"
            detected_patterns.append("List/dictionary comprehension")
        elif recursion_count > 0:
            if fibonacci_pattern > 0:
                space_complexity = "O(N)"
                detected_patterns.append("Recursive call stack (maximum depth N)")
            else:
                space_complexity = "O(N)"
                detected_patterns.append("Recursive call stack")
        elif len(re.findall(self.space_patterns['array_allocation'], code)) > 0:
            space_complexity = "O(N)"
            detected_patterns.append("Array/matrix allocation")
        elif len(re.findall(self.space_patterns['string_concatenation'], code)) > 0:
            space_complexity = "O(N)"
            detected_patterns.append("String concatenation (creates new strings)")
        
        if not detected_patterns:
            detected_patterns.append("Simple operations with constant space/time")
        
        return {
            "time_complexity": time_complexity,
            "space_complexity": space_complexity,
            "detected_patterns": detected_patterns,
            "loop_depth": loop_depth,
            "recursion_count": recursion_count
        }

def get_llm_explanation(code: str, analysis: Dict) -> Dict:
    """Get clear explanations from LLM"""
    try:
        llm = get_llm()
        
        # Get explanations
        explanation_prompt = EXPLANATION_PROMPT.format(
            code=code,
            time_complexity=analysis["time_complexity"],
            space_complexity=analysis["space_complexity"],
            detected_patterns=", ".join(analysis["detected_patterns"])
        )
        
        explanation_response = llm.invoke(explanation_prompt)
        
        # Get optimization tips
        optimization_prompt = OPTIMIZATION_PROMPT.format(
            code=code,
            time_complexity=analysis["time_complexity"],
            space_complexity=analysis["space_complexity"],
            detected_patterns=", ".join(analysis["detected_patterns"])
        )
        
        optimization_response = llm.invoke(optimization_prompt)
        
        # Parse responses
        time_explanation = "No explanation available"
        space_explanation = "No explanation available"
        
        if "TIME:" in explanation_response:
            time_part = explanation_response.split("TIME:")[1].split("SPACE:")[0].strip()
            time_explanation = time_part
        
        if "SPACE:" in explanation_response:
            space_part = explanation_response.split("SPACE:")[1].strip()
            space_explanation = space_part
        
        return {
            "time_explanation": time_explanation,
            "space_explanation": space_explanation,
            "optimization_tips": optimization_response.strip()
        }
    
    except Exception as e:
        return {
            "time_explanation": f"LLM explanation failed: {str(e)}",
            "space_explanation": f"LLM explanation failed: {str(e)}",
            "optimization_tips": "Optimization tips unavailable due to LLM error."
        }

def create_dual_complexity_chart(time_complexity: str, space_complexity: str) -> plt.Figure:
    """Create side-by-side charts for time and space complexity"""
    
    # Common complexity functions
    complexity_functions = {
        "O(1)": lambda n: np.ones_like(n),
        "O(log N)": lambda n: np.log2(n + 1),
        "O(N)": lambda n: n,
        "O(N log N)": lambda n: n * np.log2(n + 1),
        "O(N²)": lambda n: n ** 2,
        "O(N³)": lambda n: n ** 3,
        "O(2ᴺ)": lambda n: 2 ** np.minimum(n, 10)  # Cap exponential
    }
    
    n = np.linspace(1, 50, 100)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Colors for different complexities
    colors = {
        "O(1)": 'green',
        "O(log N)": 'blue', 
        "O(N)": 'orange',
        "O(N log N)": 'purple',
        "O(N²)": 'red',
        "O(N³)": 'darkred',
        "O(2ᴺ)": 'black'
    }
    
    # Plot time complexity chart
    ax1.set_title("⏱️ Time Complexity Growth", fontsize=14, fontweight='bold')
    for notation, func in complexity_functions.items():
        color = 'lightgray' if notation != time_complexity else colors.get(notation, 'red')
        alpha = 0.3 if notation != time_complexity else 1.0
        linewidth = 1 if notation != time_complexity else 3
        
        ax1.plot(n, func(n), color=color, linewidth=linewidth, alpha=alpha, label=notation)
    
    # Highlight user's time complexity
    if time_complexity in complexity_functions:
        ax1.plot(n, complexity_functions[time_complexity](n), 
                color=colors.get(time_complexity, 'red'), linewidth=4, 
                label=f"Your Code: {time_complexity}")
    
    ax1.set_xlabel("Input Size (N)")
    ax1.set_ylabel("Time/Operations")
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, 50)
    ax1.set_ylim(0, 200)
    
    # Plot space complexity chart
    ax2.set_title("💾 Space Complexity Growth", fontsize=14, fontweight='bold')
    for notation, func in complexity_functions.items():
        color = 'lightgray' if notation != space_complexity else colors.get(notation, 'blue')
        alpha = 0.3 if notation != space_complexity else 1.0
        linewidth = 1 if notation != space_complexity else 3
        
        ax2.plot(n, func(n), color=color, linewidth=linewidth, alpha=alpha, label=notation)
    
    # Highlight user's space complexity
    if space_complexity in complexity_functions:
        ax2.plot(n, complexity_functions[space_complexity](n), 
                color=colors.get(space_complexity, 'blue'), linewidth=4, 
                label=f"Your Code: {space_complexity}")
    
    ax2.set_xlabel("Input Size (N)")
    ax2.set_ylabel("Memory/Space")
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, 50)
    ax2.set_ylim(0, 200)
    
    plt.tight_layout()
    return fig

def get_performance_rating(complexity: str) -> Tuple[str, str]:
    """Get performance rating and color"""
    ratings = {
        "O(1)": ("🟢 Excellent", "success"),
        "O(log N)": ("🟢 Excellent", "success"), 
        "O(N)": ("🟡 Good", "warning"),
        "O(N log N)": ("🟡 Good", "warning"),
        "O(N²)": ("🟠 Fair", "error"),
        "O(N³)": ("🔴 Poor", "error"),
        "O(2ᴺ)": ("🔴 Very Poor", "error")
    }
    return ratings.get(complexity, ("❓ Unknown", "info"))

def display_analysis_results(analysis: Dict, explanations: Dict):
    """Display enhanced results with dual charts and optimization tips"""
    
    st.header("🔍 Comprehensive Analysis Results")
    
    # Performance ratings
    time_rating, time_color = get_performance_rating(analysis["time_complexity"])
    space_rating, space_color = get_performance_rating(analysis["space_complexity"])
    
    # Metrics with performance ratings
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("⏱️ Time Complexity", analysis["time_complexity"])
    with col2:
        st.markdown(f'<div style="text-align: center;"><h3>Performance</h3><p style="color: {"green" if "Excellent" in time_rating else "orange" if "Good" in time_rating else "red"};">{time_rating}</p></div>', unsafe_allow_html=True)
    with col3:
        st.metric("💾 Space Complexity", analysis["space_complexity"])
    with col4:
        st.markdown(f'<div style="text-align: center;"><h3>Memory Usage</h3><p style="color: {"green" if "Excellent" in space_rating else "orange" if "Good" in space_rating else "red"};">{space_rating}</p></div>', unsafe_allow_html=True)
    
    # Dual complexity visualization
    st.subheader("📊 Time & Space Complexity Growth Charts")
    st.pyplot(create_dual_complexity_chart(analysis["time_complexity"], analysis["space_complexity"]))
    
    # AI-Generated Explanations in expandable sections
    with st.expander("🧠 Why These Complexities? (Click to expand)", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("⏱️ Time Complexity Explained")
            st.info(explanations["time_explanation"])
        
        with col2:
            st.subheader("💾 Space Complexity Explained") 
            st.info(explanations["space_explanation"])
    
    # Detected patterns
    st.subheader("🔍 Code Analysis Details")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Detected Patterns:**")
        for pattern in analysis["detected_patterns"]:
            st.write(f"• {pattern}")
    
    with col2:
        st.write("**Technical Details:**")
        st.write(f"• Loop Depth: {analysis.get('loop_depth', 0)}")
        st.write(f"• Recursive Calls: {analysis.get('recursion_count', 0)}")
        st.write(f"• Analysis Method: Pattern Recognition + AI")
    
    # Optimization tips section
    st.subheader("🚀 Optimization Tips & Recommendations")
    if explanations.get("optimization_tips"):
        st.success(explanations["optimization_tips"])
    
    # Performance alerts
    if analysis["time_complexity"] in ["O(N²)", "O(N³)", "O(2ᴺ)"]:
        st.error("⚠️ **Performance Alert**: This algorithm may be very slow for large inputs! Consider optimization.")
    elif analysis["time_complexity"] in ["O(1)", "O(log N)"]:
        st.success("✅ **Excellent Performance**: This algorithm scales very well with input size!")
    elif analysis["time_complexity"] in ["O(N)", "O(N log N)"]:
        st.info("ℹ️ **Good Performance**: This algorithm has reasonable scaling for most use cases.")

def main():
    st.set_page_config(page_title="Advanced Code Complexity Analyzer", layout="wide")
    
    st.title("🚀 Advanced Code Complexity Analyzer")
    st.caption("Fast pattern detection + AI explanations + Optimization tips + Visual charts")
    
    # Enhanced sidebar with more examples
    st.sidebar.markdown("""
    ### 🛠️ How It Works
    
    **Three-Step Analysis:**
    1. **Pattern Detection** ⚡
       - Regex-based complexity detection
       - Loop depth analysis
       - Recursion pattern recognition
    
    2. **AI Explanations** 🧠
       - Plain English explanations
       - Real-world analogies
       - Why questions answered
    
    3. **Optimization Tips** 🚀
       - Actionable improvement advice
       - Performance recommendations
       - Best practices
    
    **Features:**
    - 📊 Dual complexity charts
    - 🎯 Performance ratings
    - 💡 Smart optimization tips
    """)
    
    # Code input with better placeholder
    code = st.text_area(
        "📝 Enter your Python code here:",
        height=350,
        placeholder="""# Example: Bubble Sort
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr

# Try pasting your own code!"""
    )
    
    if code.strip():
        st.subheader("📝 Code to Analyze:")
        st.code(code, language="python")
        
        # Analyze button with better styling
        if st.button("🔍 Run Complete Analysis", type="primary", use_container_width=True):
            analyzer = ComplexityAnalyzer()
            
            # Progress indicators
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Step 1: Fast pattern detection
            status_text.text("🔍 Detecting complexity patterns...")
            progress_bar.progress(33)
            analysis = analyzer.analyze_code(code)
            
            # Step 2: Get AI explanations and tips
            status_text.text("🧠 Generating AI explanations and optimization tips...")
            progress_bar.progress(66)
            explanations = get_llm_explanation(code, analysis)
            
            # Step 3: Display results
            status_text.text("📊 Preparing results...")
            progress_bar.progress(100)
            
            # Clear progress indicators
            progress_bar.empty()
            status_text.empty()
            
            # Display comprehensive results
            display_analysis_results(analysis, explanations)
    
    # Enhanced example codes
    st.sidebar.markdown("### 📋 Try These Examples:")
    
    examples = {
        "🔄 Bubble Sort (O(N²))": """def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr""",
        
        "🔍 Linear Search (O(N))": """def linear_search(arr, target):
    for i in range(len(arr)):
        if arr[i] == target:
            return i
    return -1""",
        
        "🎯 Binary Search (O(log N))": """def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1""",
        
        "🐰 Fibonacci Recursive (O(2ᴺ))": """def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)""",
        
        "📋 Matrix Multiplication (O(N³))": """def matrix_multiply(A, B):
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])
    result = [[0] * cols_B for _ in range(rows_A)]
    
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                result[i][j] += A[i][k] * B[k][j]
    return result""",
        
        "⚡ Constant Time (O(1))": """def get_first_element(arr):
    if len(arr) > 0:
        return arr[0]
    return None""",
        
        "🔢 Fibonacci DP (O(N))": """def fibonacci_dp(n):
    if n <= 1:
        return n
    
    dp = [0] * (n + 1)
    dp[1] = 1
    
    for i in range(2, n + 1):
        dp[i] = dp[i-1] + dp[i-2]
    
    return dp[n]"""
    }
    
    for name, example_code in examples.items():
        if st.sidebar.button(name, use_container_width=True):
            st.session_state['example_code'] = example_code
            st.rerun()
    
    # Handle example code loading
    if 'example_code' in st.session_state:
        # This would typically update the text area, but Streamlit doesn't support that directly
        # Instead, we can show the example and let users copy it
        with st.sidebar:
            st.success("Example loaded! Copy the code above and paste it into the text area.")

if __name__ == "__main__":
    main()