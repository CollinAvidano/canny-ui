import cv2
import numpy as np
import gradio as gr
from PIL import Image
import io


def apply_canny_edge_detection(
        image,
        low_threshold,
        high_threshold,
        kernel_size,
        l2_gradient,
        aperture_size):
    """
    Apply Canny edge detection to the input image with the given parameters.

    Args:
        image: Input image (PIL Image or numpy array)
        low_threshold: Lower threshold for edge detection
        high_threshold: Upper threshold for edge detection
        kernel_size: Size of the Gaussian kernel (must be odd)
        l2_gradient: Boolean flag for gradient calculation method
        aperture_size: Aperture size for Sobel operator

    Returns:
        Edge detected image
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Convert to grayscale if the image is RGB
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

    # Apply Canny edge detection
    edges = cv2.Canny(
        blurred,
        low_threshold,
        high_threshold,
        apertureSize=aperture_size,
        L2gradient=l2_gradient)

    return edges


def process_image(
        image,
        low_threshold,
        high_threshold,
        kernel_size,
        l2_gradient,
        aperture_size,
        show_original,
        invert_output):
    """
    Process the image and return the result based on user preferences.

    Args:
        image: Input image
        low_threshold: Lower threshold for edge detection
        high_threshold: Upper threshold for edge detection
        kernel_size: Size of the Gaussian kernel
        l2_gradient: Boolean flag for gradient calculation method
        aperture_size: Aperture size for Sobel operator
        show_original: Boolean to show original image alongside result
        invert_output: Boolean to invert the final output

    Returns:
        Processed image(s)
    """
    if image is None:
        return None, "Please upload an image first."

    try:
        # Apply Canny edge detection
        edges = apply_canny_edge_detection(
            image, low_threshold, high_threshold, kernel_size, l2_gradient, aperture_size)

        # Invert the output if requested
        if invert_output:
            edges = cv2.bitwise_not(edges)

        if show_original:
            # Convert original image to grayscale for comparison
            if isinstance(image, Image.Image):
                orig_array = np.array(image)
            else:
                orig_array = image

            if len(orig_array.shape) == 3:
                orig_gray = cv2.cvtColor(orig_array, cv2.COLOR_RGB2GRAY)
            else:
                orig_gray = orig_array

            # Create a side-by-side comparison
            # Convert edges to 3-channel for consistent display
            edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            orig_3ch = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2RGB)

            # Resize images to have the same height
            height = min(edges_3ch.shape[0], orig_3ch.shape[0])
            edges_resized = cv2.resize(
                edges_3ch,
                (int(
                    edges_3ch.shape[1] *
                    height /
                    edges_3ch.shape[0]),
                    height))
            orig_resized = cv2.resize(
                orig_3ch,
                (int(
                    orig_3ch.shape[1] *
                    height /
                    orig_3ch.shape[0]),
                    height))

            # concatenate images horizontally
            result = np.hstack((orig_resized, edges_resized))
            return result, f"edge detection completed! low threshold: {low_threshold}, high threshold: {high_threshold}, kernel size: {kernel_size}, aperture size: {aperture_size}, l2 gradient: {l2_gradient}, inverted: {invert_output}"
        else:
            # convert edges to rgb for display
            edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            return edges_rgb, f"edge detection completed! low threshold: {low_threshold}, high threshold: {high_threshold}, kernel size: {kernel_size}, aperture size: {aperture_size}, l2 gradient: {l2_gradient}, inverted: {invert_output}"

    except Exception as e:
        return None, f"Error processing image: {str(e)}"


def create_demo():
    """
    Create and configure the Gradio interface.

    Returns:
        Gradio interface
    """
    # Define the interface
    with gr.Blocks(title="Canny Edge Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🖼️ Canny Edge Detector")
        gr.Markdown(
            "Upload an image and adjust the parameters to detect edges using the Canny algorithm.")

        with gr.Row():
            with gr.Column(scale=1):
                # Input image
                input_image = gr.Image(label="Upload Image", type="pil")

                # Parameters
                gr.Markdown("### ⚙️ Parameters")

                with gr.Row():
                    low_threshold = gr.Slider(
                        minimum=0, maximum=255, value=50, step=1,
                        label="Low Threshold", info="Lower threshold for edge detection"
                    )
                    high_threshold = gr.Slider(
                        minimum=0, maximum=255, value=150, step=1,
                        label="High Threshold", info="Upper threshold for edge detection"
                    )

                with gr.Row():
                    kernel_size = gr.Slider(
                        minimum=1, maximum=31, value=5, step=2,
                        label="Kernel Size", info="Size of Gaussian kernel (must be odd)"
                    )
                    aperture_size = gr.Slider(
                        minimum=3,
                        maximum=7,
                        value=3,
                        step=2,
                        label="Aperture Size",
                        info="Aperture size for Sobel operator (3, 5, or 7)")

                with gr.Row():
                    l2_gradient = gr.Checkbox(
                        label="L2 Gradient", value=False,
                        info="Use L2 norm for gradient calculation"
                    )

                show_original = gr.Checkbox(
                    label="Show Original Image", value=True,
                    info="Display original image alongside result"
                )

                invert_output = gr.Checkbox(
                    label="Invert Output", value=True,
                    info="Invert the final output"
                )

                # Process button
                process_btn = gr.Button("🔍 Detect Edges", variant="primary", size="lg")

            with gr.Column(scale=1):
                # Output
                output_image = gr.Image(label="Edge Detection Result")
                output_text = gr.Textbox(label="Status", interactive=False)

        # Examples
        gr.Markdown("### 📸 Example Images")
        gr.Examples(
            examples=[
                ["https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Google_2015_logo.svg/1200px-Google_2015_logo.svg.png"],
                ["https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa%2C_by_Leonardo_da_Vinci%2C_from_C2RMF_retouched.jpg/687px-Mona_Lisa%2C_by_Leonardo_da_Vinci%2C_from_C2RMF_retouched.jpg"],
                ["https://upload.wikimedia.org/wikipedia/commons/thumb/4/4b/Apple_park_cupertino_2019.jpg/1200px-Apple_park_cupertino_2019.jpg"]],
            inputs=input_image,
            label="Try these example images")

        # Information
        with gr.Accordion("ℹ️ About Canny Edge Detection", open=False):
            gr.Markdown("""
            **Canny Edge Detection** is a multi-stage algorithm developed by John F. Canny in 1986. It's widely used for edge detection in computer vision applications.

            ### How it works:
            1. **Gaussian Blur**: Reduces noise in the image
            2. **Gradient Calculation**: Computes intensity gradients
            3. **Non-maximum Suppression**: Removes non-edge pixels
            4. **Double Thresholding**: Uses two thresholds to detect strong and weak edges
            5. **Edge Tracking**: Connects weak edges to strong edges

            ### Parameters:
            - **Low Threshold**: Pixels below this are rejected
            - **High Threshold**: Pixels above this are considered strong edges
            - **Kernel Size**: Size of the Gaussian blur kernel
            - **Aperture Size**: Size of the Sobel operator aperture (3, 5, or 7)
            - **L2 Gradient**: Use L2 norm instead of L1 for gradient calculation

            ### Tips:
            - A good starting ratio is 1:3 (low:high threshold)
            - Larger kernel sizes create more blur
            - Aperture size affects gradient calculation precision (3=fast, 7=accurate)
            - L2 gradient is more accurate but computationally expensive
            """)

        # Event handler
        process_btn.click(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        # Auto-process when parameters change
        input_image.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        low_threshold.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        high_threshold.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        kernel_size.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        l2_gradient.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        show_original.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        invert_output.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

        aperture_size.change(
            fn=process_image,
            inputs=[
                input_image,
                low_threshold,
                high_threshold,
                kernel_size,
                l2_gradient,
                aperture_size,
                show_original,
                invert_output],
            outputs=[
                output_image,
                output_text])

    return demo


def main():
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )


if __name__ == "__main__":
    main()
