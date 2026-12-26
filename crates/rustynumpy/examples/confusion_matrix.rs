// Compares predicted classes with the right ones. In Python:
//
//     import numpy as np
//
//     labels = np.array(["cat", "dog", "bird", "dog", "cat", "bird"])
//     classes, index = np.unique(labels, return_inverse=True)
//     one_hot = np.zeros((labels.size, classes.size), dtype=np.float32)
//     one_hot[np.arange(labels.size), index] = 1
//     print(classes, index)
//     print(one_hot)
//     assert np.array_equal(classes[one_hot.argmax(axis=1)], labels)
//     assert np.array_equal(np.eye(classes.size)[index], one_hot)
//
//     predicted = np.array([1, 2, 0, 2, 0, 0])
//     confusion = np.zeros((3, 3), dtype=int)
//     np.add.at(confusion, (index, predicted), 1)
//     print(confusion)
//     print("accuracy", (confusion.trace() / confusion.sum()).round(3))
//     print("recall", np.diag(confusion) / confusion.sum(axis=1))

use np::ufunc::ADD;
use rustynumpy as np;

fn main() -> np::Result<()> {
    let labels = np::array(["cat", "dog", "bird", "dog", "cat", "bird"]);
    let (classes, index) = np::unique_inverse(&labels, ())?;
    let mut one_hot = np::zeros((labels.size(), classes.size()), np::float32)?;
    one_hot.set((np::arange(labels.size())?, &index), 1)?;
    println!("{classes} {index}");
    println!("{one_hot}");
    assert_eq!(classes.get(one_hot.argmax(1)?)?, labels);
    assert_eq!(np::eye(classes.size(), ())?.get(&index)?, one_hot);

    let predicted = np::array([1, 2, 0, 2, 0, 0]);
    let mut confusion = np::zeros((3, 3), np::int64)?;
    ADD.at(&mut confusion, (&index, &predicted), 1)?;
    println!("{confusion}");
    let accuracy = confusion.trace(())? / confusion.sum(())?;
    println!("accuracy {}", accuracy.round(3)?);
    println!("recall {}", np::diag(&confusion, ())? / confusion.sum(1)?);
    Ok(())
}
