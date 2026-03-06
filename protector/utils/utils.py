import logging


def get_logger(name):
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%m/%d/%Y %H:%M:%S'
    )
    return logging.getLogger(name)


def count_element(elements):
    """count the number of times each element appears in the sequence"""
    counts = {}
    for elem in elements:
        counts[elem] = counts.get(elem, 0) + 1
    return counts


def get_topk_keys(counts: dict, k: int, descending=True, return_list=False):
    """return the top k keys in the dictionary {key_1: count_1, key_2: count_2, ...}"""
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=descending)
    keys = [item[0] for item in sorted_counts[:k]]
    return keys[0] if k == 1 and not return_list else keys


def remove_non_ascii(text):
    """remove non-ascii characters from the input text"""
    return text.encode('ascii', 'ignore').decode('ascii')


def add_dummy_class(code: str, language: str) -> str:
    """Add a dummy class to the code to ensure it is valid for parsing."""
    if language == 'python':
        prefix = 'class DummyClass: # DUMMY_START_ORIGINAL\n'
        return prefix + code
    elif language == 'java':
        prefix = 'public class DummyClass { // DUMMY_START_ORIGINAL\n'
        suffix = '\n} // DUMMY_END_ORIGINAL'
        return prefix + code + suffix
    else:
        raise ValueError(f"Unsupported language: {language}.")


def remove_dummy_class(code: str, language: str) -> str:
    """Remove the dummy class from the code to restore the original code."""
    if language == 'python':
        return code.replace('class DummyClass: # DUMMY_START_ORIGINAL\n', '')
    elif language == 'java':
        return code.replace('public class DummyClass { // DUMMY_START_ORIGINAL\n', '').replace('\n} // DUMMY_END_ORIGINAL', '')
    else:
        raise ValueError(f"Unsupported language: {language}.")
