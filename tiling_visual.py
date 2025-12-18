import numpy as np
import matplotlib.pyplot as plt

def visualize_tiled_linear():
    # -----------------------------
    # Problem parameters (small & visualizable)
    # -----------------------------
    batch   = 1
    in_dim  = 32
    out_dim = 32

    tile_in  = 4
    tile_out = 4

    output_indices = []
    input_indices  = []
    weight_indices = []
    iterations     = []

    iteration = 0

    # -----------------------------
    # Loop structure mirrors C++ exactly
    # -----------------------------
    for b in range(batch):
        for o0 in range(0, out_dim, tile_out):
            o_max = min(o0 + tile_out, out_dim)

            for i0 in range(0, in_dim, tile_in):
                i_max = min(i0 + tile_in, in_dim)

                for o in range(o0, o_max):
                    for i in range(i0, i_max):
                        iteration += 1
                        iterations.append(iteration)

                        # Flattened indices (same as C++)
                        out_idx = b * out_dim + o
                        in_idx  = b * in_dim + i
                        wgt_idx = o * in_dim + i

                        output_indices.append(out_idx)
                        input_indices.append(in_idx)
                        weight_indices.append(wgt_idx)

    # -----------------------------
    # Plot
    # -----------------------------
    data  = [output_indices, input_indices, weight_indices]
    return data, iterations

def visualize_tiled_conv():
    # -----------------------------
    # Problem parameters (small on purpose)
    # -----------------------------
    C_in  = 64  // 4
    C_out = 128 // 4
    H     = 10
    W     = 10
    K     = 3

    tile_cin = 1
    tile_co  = 1
    tile_h   = 1
    tile_w   = 1

    H_out = H - K #+ 1
    W_out = W - K #+ 1

    output_indices = []
    input_indices  = []
    weight_indices = []
    iterations     = []

    iteration = 0

    # -----------------------------
    # Loop structure mirrors C++ exactly
    # -----------------------------
    for co0 in range(0, C_out, tile_co):
        co_max = min(co0 + tile_co, C_out)

        for h0 in range(0, H_out, tile_h):
            h_max = min(h0 + tile_h, H_out)

            for w0 in range(0, W_out, tile_w):
                w_max = min(w0 + tile_w, W_out)

                for co in range(co0, co_max):
                    for h in range(h0, h_max):
                        for w in range(w0, w_max):

                            for ci0 in range(0, C_in, tile_cin):
                                ci_max = min(ci0 + tile_cin, C_in)

                                for ci in range(ci0, ci_max):
                                    for kh in range(K):
                                        for kw in range(K):
                                            iteration += 1
                                            iterations.append(iteration)

                                            # Flattened indices (same as C++)
                                            out_idx = co * H_out * W_out + h * W_out + w
                                            in_idx  = ci * H * W + (h + kh) * W + (w + kw)
                                            wgt_idx = co * C_in * K * K + ci * K * K + kh * K + kw

                                            output_indices.append(out_idx)
                                            input_indices.append(in_idx)
                                            weight_indices.append(wgt_idx)

    # -----------------------------
    # Plot
    # -----------------------------
    data  = [output_indices, input_indices, weight_indices]
    return data, iterations

def plot_data(data, iterations, layer_name=""):
    [output_indices, input_indices, weight_indices] = data
    names = ["outputs", "inputs", "weights"]

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))

    for i, ax in enumerate(axes):
        ax.scatter(iterations, data[i], s=5)
        ax.set_title(f"{names[i]} ({layer_name})")
        ax.set_ylabel("Data Index")
        ax.set_xlabel("Data Access Iteration")

    plt.tight_layout()
    plt.savefig(f"untiled_{layer_name}.png")
    plt.show()

    
    
def average_time_to_reuse(index_history: list):
    avg_reuse = []
    unique_idxs = set(index_history)
    
    for unique_idx in unique_idxs:
        avgs = []
        first_occurence = True
        for idx, item in enumerate(index_history):
            if item == unique_idx:
                # print(f"{unique_idx}, {item}")
                if first_occurence:
                    first_occurence = False
                    first_idx = idx
                else:
                    first_occurence = True
                    avgs.append(idx-first_idx)
                
        if len(avgs) == 0: continue
        avg = sum(avgs) // len(avgs)
        avg_reuse.append(avg)
    print(sum(avg_reuse) // len(avg_reuse))
        # print(f"idx {unique_idx} -> {avg}")
        
    
if __name__ == "__main__":
    data_conv, iterations_conv = visualize_tiled_conv()
    data_linear, iterations_linear = visualize_tiled_linear()
    plot_data(data_conv, iterations_conv, "conv")
    # plot_data(data_linear, iterations_linear, "linear")
    
    