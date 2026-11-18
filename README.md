# Fall-2026-COMP-6701-product-quant
Implementing vector search and product quantization

Download the SIFT1m dataset using the dataset_sift1m script then run convert_sift1m_to_np.py. 
It should create a folder "data" with the right file. You'll should have a sift1m folder containing 8 tfrecord for the complete dataset and 1 tfrecord for the test set. More info on the tensorflow dataset, we'll be using: https://www.tensorflow.org/datasets/catalog/sift1m

In addition, you should have 4 .npy file. Those contains the numpy arrays for the dataset: sift1m_database.npy for complete dataset and the 3 other are for the test set. In the notebook, it is explain how the tests arrays are splited. 