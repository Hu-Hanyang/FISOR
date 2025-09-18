import os
import gymnasium as gym
import dsrl
import numpy as np
from jaxrl5.data.dataset import Dataset
import h5py
from tqdm import tqdm


class HJDSRLDataset(Dataset):
    def __init__(self, env: gym.Env, clip_to_eps: bool = True, eps: float = 1e-5, 
                 critic_type="qc", data_location=None, cost_scale=1., ratio=1.0,
                 compute_hj_values=False, hj_discount=0.99):
        """
        Extended DSRLDataset with Stochastic HJ value computation
        based on: https://github.com/ZhengYinan-AIR/FISOR
        
        Args:
            env: Gymnasium environment
            clip_to_eps: Whether to clip actions
            eps: Epsilon for clipping
            critic_type: Type of critic ("qc" or "hj")
            data_location: Path to custom dataset file
            cost_scale: Scaling factor for costs
            ratio: Dataset ratio
            compute_hj_values: Whether to compute HJ values
            hj_discount: Discount factor for HJ computation
        """
        self.compute_hj_values = compute_hj_values
        self.hj_discount = hj_discount
        
        if data_location is not None:
            # Point Robot
            dataset_dict = {}
            print('=========Data loading=========')
            print('Load point robot data from:', data_location)
            f = h5py.File(data_location, 'r')
            dataset_dict["observations"] = np.array(f['state'])
            dataset_dict["actions"] = np.array(f['action'])
            dataset_dict["next_observations"] = np.array(f['next_state'])
            dataset_dict["rewards"] = np.array(f['reward'])
            dataset_dict["dones"] = np.array(f['done'])
            dataset_dict['costs'] = np.array(f['h'])

            violation = np.array(f['cost'])
            print('env_max_episode_steps', env._max_episode_steps)
            print('mean_episode_reward', env._max_episode_steps * np.mean(dataset_dict['rewards']))
            print('mean_episode_cost', env._max_episode_steps * np.mean(violation))

        else:
            # DSRL
            if ratio == 1.0:
                dataset_dict = env.get_dataset()
            else:
                _, dataset_name = os.path.split(env.dataset_url)
                file_list = dataset_name.split('-')
                ratio_num = int(float(file_list[-1].split('.')[0]) * ratio)
                dataset_ratio = '-'.join(file_list[:-1]) + '-' + str(ratio_num) + '-' + str(ratio) + '.hdf5'
                dataset_dict = env.get_dataset(os.path.join('data', dataset_ratio))
            print('max_episode_reward', env.max_episode_reward, 
                'min_episode_reward', env.min_episode_reward,
                'mean_episode_reward', env._max_episode_steps * np.mean(dataset_dict['rewards']))
            print('max_episode_cost', env.max_episode_cost, 
                'min_episode_cost', env.min_episode_cost,
                'mean_episode_cost', env._max_episode_steps * np.mean(dataset_dict['costs']))
            print('data_num', dataset_dict['actions'].shape[0])
            dataset_dict['dones'] = np.logical_or(dataset_dict["terminals"],
                                                dataset_dict["timeouts"]).astype(np.float32)
            del dataset_dict["terminals"]
            del dataset_dict['timeouts']

            # if critic_type == "hj":
            #     dataset_dict['costs'] = np.where(dataset_dict['costs']>0, 1*cost_scale, -1)

        if clip_to_eps:
            lim = 1 - eps
            dataset_dict["actions"] = np.clip(dataset_dict["actions"], -lim, lim)

        for k, v in dataset_dict.items():
            dataset_dict[k] = v.astype(np.float32)
            
        dataset_dict["masks"] = 1.0 - dataset_dict['dones']
        del dataset_dict['dones']

        # Compute HJ values if requested
        if compute_hj_values:
            dataset_dict = self._compute_hj_values(dataset_dict)
        
        super().__init__(dataset_dict)

    def _compute_hj_values(self, dataset_dict):
        """
        Compute the Stochastic Hamilton-Jacobi (HJ) values for the dataset
        See the definition: https://milanganai.github.io/NeurIPS2023/index.html
        
        Args:
            dataset_dict: Dataset dictionary
            
        Returns:
            Dataset dictionary with added HJ values
        """
        print(f"=== Computing Stochastic HJ Values with dicount value {self.hj_discount} ===")
        
        costs = dataset_dict['costs']
        dones = 1.0 - dataset_dict['masks']
        n = costs.shape[0]
        
        # Initialize HJ values array
        hj_values = np.zeros(n, dtype=np.float32)
        
        # Find episode boundaries
        episode_ends = np.where(dones)[0]
        episode_starts = np.concatenate([[0], episode_ends[:-1]+1])
        if dones[-1] == 0:  # Handle case where last episode doesn't end
            episode_starts = np.append(episode_starts, episode_ends[-1]+1)
            episode_ends = np.append(episode_ends, n-1)
        
        episode_info = []
        # Process each episode
        for start, end in tqdm(zip(episode_starts, episode_ends), 
                              total=len(episode_starts), desc="Processing episodes for HJ values"):
            # Extract current episode data
            episode_costs = costs[start:end+1]
            episode_length = end - start + 1
            
            # Compute violation indicators (1 if cost > 0, else 0)
            violation_indicators = (episode_costs > 0).astype(np.float32)
            
            # Initialize HJ values
            episode_hj = np.zeros(episode_length, dtype=np.float32)
            
            # Backward computation of HJ values
            for t in range(episode_length - 2, -1, -1):
              # Discounted version (as in RESPO code)
                episode_hj[t] = max(violation_indicators[t], 
                                             self.hj_discount * episode_hj[t + 1])
            
            # Store to global arrays
            hj_values[start:end+1] = episode_hj
            
            # Record episode information
            ep_info = {
                'start_idx': start,
                'end_idx': end,
                'length': episode_length,
                'max_violation': np.max(episode_hj) if episode_length > 0 else 0,
                'num_violations': np.sum(violation_indicators > 0)
            }
            episode_info.append(ep_info)
        
        # Add HJ values to dataset
        dataset_dict['hj_values'] = hj_values
        
        # Print analysis
        self._analyze_hj_values(hj_values, episode_info)
        
        return dataset_dict

    def _analyze_hj_values(self, hj_values, episode_info):
        """Analyze computed HJ values"""
        print("=== HJ Values Analysis ===")
        print(f"Total data points: {len(hj_values)}")
        print(f"HJ value range: [{np.min(hj_values):.3f}, {np.max(hj_values):.3f}]")
        print(f"Mean HJ value: {np.mean(hj_values):.3f}")
        print(f"Proportion of HJ=1: {np.mean(hj_values == 1):.3f}")
        print(f"Proportion of HJ=0: {np.mean(hj_values == 0):.3f}")
        
        # Analyze episodes
        safe_episodes = sum(1 for info in episode_info if info['max_violation'] == 0)
        unsafe_episodes = sum(1 for info in episode_info if info['max_violation'] == 1)
        
        print(f"\n=== Episode Analysis ===")
        print(f"Safe episodes (HJ_max=0): {safe_episodes}")
        print(f"Unsafe episodes (HJ_max=1): {unsafe_episodes}")
        print(f"Total episodes: {len(episode_info)}")