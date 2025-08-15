#!/usr/bin/env python3
"""
Script to generate validation loss graph from training logs.
Creates a PNG graph showing validation MAPE over training epochs.
"""

import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path

def parse_training_logs():
    """Parse the training logs and extract epoch and validation MAPE data."""
    
    # Training logs data as provided by the user
    log_text = """
och: 50 (Best: 9), train_loss: 0.25616423562352136, train_mape: 3.11272403733424, val_mape: 1.1433886973371907
Training MLP epochs:   2%|███▌                                                                                                                                                  | 48/2000 [00:00<00:12, 161.41it/sEpoch: 100 (Best: 99), train_loss: 0.04772293869708035, train_mape: 2.1073094056564554, val_mape: 0.4057154718784728
Training MLP epochs:   5%|███████▍                                                                                                                                              | 99/2000 [00:00<00:11, 166.96it/sEpoch: 150 (Best: 142), train_loss: 0.025440485530169064, train_mape: 0.8110552806367999, val_mape: 0.24505607112772856
Training MLP epochs:   7%|██████████                                                                                                                                           | 135/2000 [00:00<00:11, 169.16it/sEpoch: 200 (Best: 198), train_loss: 0.016810124140479932, train_mape: 0.9278179606525339, val_mape: 0.2236298045434518
Training MLP epochs:   9%|██████████████                                                                                                                                       | 189/2000 [00:01<00:10, 170.06it/sEpoch: 250 (Best: 239), train_loss: 0.012539494968035443, train_mape: 1.7421687988757488, val_mape: 0.176220135176484
INFO:     127.0.0.1:50288 - "GET /models/test-graph/status?tail=200 HTTP/1.1" 200 OK                                                                                           | 243/2000 [00:01<00:10, 170.77it/s]
                                                                                                                                                                                                                  Epoch: 300 (Best: 294), train_loss: 0.010886706847752415, train_mape: 0.5035159088563826, val_mape: 0.15958755135151134
Training MLP epochs:  15%|██████████████████████                                                                                                                               | 296/2000 [00:01<00:10, 169.76it/sEpoch: 350 (Best: 347), train_loss: 0.009229481148165113, train_mape: 1.4749141133344141, val_mape: 0.14991368399120975
Training MLP epochs:  18%|██████████████████████████                                                                                                                           | 350/2000 [00:02<00:09, 170.58it/sEpoch: 400 (Best: 399), train_loss: 0.009159060818639741, train_mape: 0.830631936888503, val_mape: 0.12980954963987412
Training MLP epochs:  19%|████████████████████████████▊                                                                                                                        | 386/2000 [00:02<00:09, 171.16it/sEpoch: 450 (Best: 446), train_loss: 0.008463944363378044, train_mape: 0.418664856106573, val_mape: 0.1271240697481997
Training MLP epochs:  22%|████████████████████████████████▊                                                                                                                    | 440/2000 [00:02<00:09, 171.79it/sEpoch: 500 (Best: 466), train_loss: 0.007266657106596656, train_mape: 0.8692714652894966, val_mape: 0.11139381754623955
Training MLP epochs:  25%|████████████████████████████████████▊                                                                                                                | 494/2000 [00:02<00:08, 171.61it/sEpoch: 550 (Best: 541), train_loss: 0.006037769516522674, train_mape: 0.2304317221711795, val_mape: 0.10781874438865464
Training MLP epochs:  27%|████████████████████████████████████████▊                                                                                                            | 548/2000 [00:03<00:08, 165.76it/sEpoch: 600 (Best: 597), train_loss: 0.006062287991724597, train_mape: 0.7986487570168063, val_mape: 0.09725756423274608
Training MLP epochs:  30%|████████████████████████████████████████████▋                                                                                                        | 599/2000 [00:03<00:08, 157.94it/sEpoch: 650 (Best: 609), train_loss: 0.005703392446599443, train_mape: 0.4289038902854031, val_mape: 0.0976315189185462
Training MLP epochs:  32%|████████████████████████████████████████████████▏                                                                                                    | 647/2000 [00:03<00:08, 158.97it/sEpoch: 700 (Best: 654), train_loss: 0.005145761409788153, train_mape: 0.7561373042574082, val_mape: 0.0944161758882361
Training MLP epochs:  35%|███████████████████████████████████████████████████▊                                                                                                 | 696/2000 [00:04<00:08, 159.50it/sEpoch: 750 (Best: 717), train_loss: 0.004766834435265978, train_mape: 0.11005145352940694, val_mape: 0.08021609053542218
Training MLP epochs:  37%|███████████████████████████████████████████████████████▌                                                                                             | 746/2000 [00:04<00:07, 160.56it/sEpoch: 800 (Best: 787), train_loss: 0.00410740657569955, train_mape: 0.2432591771775407, val_mape: 0.07694371582836786
Training MLP epochs:  40%|███████████████████████████████████████████████████████████▍                                                                                         | 797/2000 [00:04<00:07, 156.88it/sEpoch: 850 (Best: 849), train_loss: 0.004103056140271466, train_mape: 0.25110512584533495, val_mape: 0.06477032668467843
Training MLP epochs:  42%|███████████████████████████████████████████████████████████████▏                                                                                     | 848/2000 [00:05<00:07, 162.87it/sEpoch: 900 (Best: 893), train_loss: 0.0037813117499955235, train_mape: 0.10514020464691268, val_mape: 0.0586823174715591
Training MLP epochs:  45%|██████████████████████████████████████████████████████████████████▉                                                                                  | 899/2000 [00:05<00:06, 164.35it/sEpoch: 950 (Best: 948), train_loss: 0.0039489473672743875, train_mape: 0.11699798852536694, val_mape: 0.05002639057211795
Training MLP epochs:  48%|██████████████████████████████████████████████████████████████████████▊                                                                              | 950/2000 [00:05<00:06, 167.31it/sEpoch: 1000 (Best: 948), train_loss: 0.0038908483467410327, train_mape: 0.20710830797131674, val_mape: 0.047905953111227584
Training MLP epochs:  49%|█████████████████████████████████████████████████████████████████████████▍                                                                           | 985/2000 [00:05<00:06, 167.97it/sEpoch: 1050 (Best: 1029), train_loss: 0.0039024344154608413, train_mape: 0.15115859269625115, val_mape: 0.04213955777448929
Training MLP epochs:  52%|████████████████████████████████████████████████████████████████████████████▋                                                                       | 1037/2000 [00:06<00:05, 169.41it/sEpoch: 1100 (Best: 1053), train_loss: 0.0038564638932594795, train_mape: 0.0841562307489858, val_mape: 0.04088524867775766
Training MLP epochs:  54%|████████████████████████████████████████████████████████████████████████████████▌                                                                   | 1089/2000 [00:06<00:05, 166.48it/sEpoch: 1150 (Best: 1109), train_loss: 0.0034548668928801353, train_mape: 0.2508208857599458, val_mape: 0.038522763240329126
Training MLP epochs:  57%|████████████████████████████████████████████████████████████████████████████████████▌                                                               | 1142/2000 [00:06<00:05, 168.62it/sEpoch: 1200 (Best: 1193), train_loss: 0.0039095672468725745, train_mape: 0.1364413540349319, val_mape: 0.03609449813289056
Training MLP epochs:  60%|████████████████████████████████████████████████████████████████████████████████████████▍                                                           | 1195/2000 [00:07<00:04, 169.83it/sEpoch: 1250 (Best: 1242), train_loss: 0.0033977017105792716, train_mape: 0.2921981006812325, val_mape: 0.03279113799944795
Training MLP epochs:  62%|████████████████████████████████████████████████████████████████████████████████████████████▏                                                       | 1246/2000 [00:07<00:04, 168.63it/sEpoch: 1300 (Best: 1242), train_loss: 0.0036863139624586125, train_mape: 0.1666732314027912, val_mape: 0.029325181240862766
Training MLP epochs:  65%|████████████████████████████████████████████████████████████████████████████████████████████████                                                    | 1298/2000 [00:07<00:04, 168.59it/sEpoch: 1350 (Best: 1329), train_loss: 0.003561740852686455, train_mape: 0.11722599757630468, val_mape: 0.02890275655774604
Training MLP epochs:  67%|███████████████████████████████████████████████████████████████████████████████████████████████████▊                                                | 1349/2000 [00:08<00:04, 160.02it/sEpoch: 1400 (Best: 1329), train_loss: 0.0036979300188500186, train_mape: 0.36272045618999915, val_mape: 0.037100138932007955
"""
    
    epochs = []
    val_mapes = []
    train_losses = []
    train_mapes = []
    
    # Regular expressions to parse the different log formats
    # Format 1: "Epoch: 300 (Best: 294), train_loss: 0.010886706847752415, train_mape: 0.5035159088563826, val_mape: 0.15958755135151134"
    pattern1 = r'Epoch:\s*(\d+)\s*\([^)]+\),\s*train_loss:\s*([\d.]+),\s*train_mape:\s*([\d.]+),\s*val_mape:\s*([\d.]+)'
    
    # Format 2: "och: 50 (Best: 9), train_loss: 0.25616423562352136, train_mape: 3.11272403733424, val_mape: 1.1433886973371907"
    pattern2 = r'och:\s*(\d+)\s*\([^)]+\),\s*train_loss:\s*([\d.]+),\s*train_mape:\s*([\d.]+),\s*val_mape:\s*([\d.]+)'
    
    lines = log_text.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Try pattern 1 first (Epoch format)
        match = re.search(pattern1, line)
        if match:
            epoch = int(match.group(1))
            train_loss = float(match.group(2))
            train_mape = float(match.group(3))
            val_mape = float(match.group(4))
            
            epochs.append(epoch)
            train_losses.append(train_loss)
            train_mapes.append(train_mape)
            val_mapes.append(val_mape)
            continue
        
        # Try pattern 2 (och format)
        match = re.search(pattern2, line)
        if match:
            epoch = int(match.group(1))
            train_loss = float(match.group(2))
            train_mape = float(match.group(3))
            val_mape = float(match.group(4))
            
            epochs.append(epoch)
            train_losses.append(train_loss)
            train_mapes.append(train_mape)
            val_mapes.append(val_mape)
    
    return epochs, val_mapes, train_losses, train_mapes

def create_validation_loss_graph():
    """Create and save the validation loss graph."""
    
    # Parse the data
    epochs, val_mapes, train_losses, train_mapes = parse_training_logs()
    
    if not epochs:
        print("No training data found in logs!")
        return
    
    print(f"Parsed {len(epochs)} data points from training logs")
    print(f"Epoch range: {min(epochs)} - {max(epochs)}")
    print(f"Val MAPE range: {min(val_mapes):.6f} - {max(val_mapes):.6f}")
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Plot validation MAPE
    plt.subplot(2, 2, 1)
    plt.plot(epochs, val_mapes, 'b-', linewidth=2, label='Validation MAPE')
    plt.xlabel('Epoch')
    plt.ylabel('Validation MAPE')
    plt.title('Validation MAPE vs Epoch')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot training loss
    plt.subplot(2, 2, 2)
    plt.plot(epochs, train_losses, 'r-', linewidth=2, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss vs Epoch')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot training MAPE
    plt.subplot(2, 2, 3)
    plt.plot(epochs, train_mapes, 'g-', linewidth=2, label='Training MAPE')
    plt.xlabel('Epoch')
    plt.ylabel('Training MAPE')
    plt.title('Training MAPE vs Epoch')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot both validation and training MAPE for comparison
    plt.subplot(2, 2, 4)
    plt.plot(epochs, val_mapes, 'b-', linewidth=2, label='Validation MAPE')
    plt.plot(epochs, train_mapes, 'g-', linewidth=2, label='Training MAPE')
    plt.xlabel('Epoch')
    plt.ylabel('MAPE')
    plt.title('Training vs Validation MAPE')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # Save the plot
    output_path = Path(__file__).parent / 'validation_loss_graph.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Validation loss graph saved to: {output_path}")
    
    # Also create a focused validation MAPE only graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_mapes, 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Epoch')
    plt.ylabel('Validation MAPE')
    plt.title('Validation MAPE During Training')
    plt.grid(True, alpha=0.3)
    
    # Add some annotations for key points
    min_val_mape = min(val_mapes)
    min_epoch = epochs[val_mapes.index(min_val_mape)]
    plt.annotate(f'Best: {min_val_mape:.6f} at epoch {min_epoch}', 
                xy=(min_epoch, min_val_mape), 
                xytext=(min_epoch + 200, min_val_mape + 0.05),
                arrowprops=dict(arrowstyle='->', color='red'))
    
    plt.tight_layout()
    
    # Save the focused validation graph
    focused_output_path = Path(__file__).parent / 'validation_mape_focused.png'
    plt.savefig(focused_output_path, dpi=300, bbox_inches='tight')
    print(f"Focused validation MAPE graph saved to: {focused_output_path}")
    
    plt.show()

if __name__ == "__main__":
    create_validation_loss_graph()